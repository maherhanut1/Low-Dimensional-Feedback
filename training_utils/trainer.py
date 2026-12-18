import os
import copy
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import torch
import torch.distributed as dist
from torch.amp import autocast
from typing import List, Callable, Tuple, Optional

class Trainer:
	def __init__(self,
				 model: torch.nn.Module,
				 optimizers: List[torch.optim.Optimizer],
				 schedulers: List[object],
				 train_loader,
				 test_loader,
				 metrics: List[Callable],
				 num_epochs: int,
				 loss_fns: List[Tuple[Callable, float]],
				 log_dir: str = 'runs/exp',
				 checkpoint_dir: str = 'checkpoints',
				 device: str = None,
				 model_modify_fns: List[Callable] = None,
				 model_modify_iters: int = None,
				 use_amp: bool = True,
				 grad_clip: float = None,
				 mixup_cutmix_fn = None,
				 ema_decay: Optional[float] = None,
				 rank: int = 0,
				 train_sampler = None,
				 save_optimizer_state: bool = True,
				 checkpoint_every: int = 50):
		self.device = device if device is not None else (torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
		self.model = model.to(self.device)
		self.optimizers = optimizers
		self.schedulers = schedulers
		self.train_loader = train_loader
		self.test_loader = test_loader
		self.metrics = metrics
		self.num_epochs = num_epochs
		# Save a checkpoint every N epochs; 0 = only the final one
		self.checkpoint_every = checkpoint_every
		self.loss_fns = loss_fns
		self.writer = SummaryWriter(log_dir=log_dir)
		self.checkpoint_dir = checkpoint_dir
		# False: checkpoints hold the weights only (for analysis; can't resume training from them)
		self.save_optimizer_state = save_optimizer_state
		self.model_modify_fns = model_modify_fns if model_modify_fns is not None else []
		self.model_modify_iters = model_modify_iters
		self.use_amp = use_amp and torch.cuda.is_available()
		self.scaler = None  # Not needed for bfloat16
		self.grad_clip = grad_clip
		self.mixup_cutmix_fn = mixup_cutmix_fn
		self.rank = rank
		self.train_sampler = train_sampler
		# EMA setup — only active when ema_decay is provided
		self.ema_decay = ema_decay
		# Per-epoch eval results (list of {'epoch', 'total_loss', 'metrics'}), filled by log_tensorboard
		self.eval_history = []
		if ema_decay is not None:
			# Unwrap torch.compile wrapper (_orig_mod) before deepcopying,
			# so EMA parameters align 1-to-1 with the real nn.Module parameters
			unwrapped = getattr(self.model, '_orig_mod', self.model)
			self.ema_model = copy.deepcopy(unwrapped)
			self.ema_model.eval()
			for p in self.ema_model.parameters():
				p.requires_grad_(False)
		else:
			self.ema_model = None
		os.makedirs(self.checkpoint_dir, exist_ok=True)

	def train(self):
		total_iterations = 0
		num_batches = len(self.train_loader)
		for epoch in range(self.num_epochs):
			# Ensure different shuffling per epoch when using DistributedSampler
			if self.train_sampler is not None:
				self.train_sampler.set_epoch(epoch)
			print(f"Epoch {epoch+1}/{self.num_epochs}")
			self.model.train()
			# Running train loss/metrics, summed over samples on-device (no per-batch sync)
			train_acc = self._new_train_accumulator()
			pbar = tqdm(enumerate(self.train_loader), total=num_batches, desc=f"Epoch {epoch+1}")
			for batch_idx, batch in pbar:
				inputs, targets = batch
				inputs = inputs.to(self.device)
				targets = targets.to(self.device)

				# Apply Mixup / CutMix if configured (no-op when mixup_cutmix_fn is None)
				if self.mixup_cutmix_fn is not None:
					inputs, targets = self.mixup_cutmix_fn(inputs, targets)

				for opt in self.optimizers:
					opt.zero_grad()
				with autocast('cuda', dtype=torch.bfloat16, enabled=self.use_amp):
					outputs = self.model(inputs)
					total_loss = 0.0
					for loss_fn, weight in self.loss_fns:
						total_loss = total_loss + weight * loss_fn(outputs, targets)
				self._accumulate_train_stats(train_acc, outputs, targets, total_loss)
				total_loss.backward()
				if self.grad_clip is not None:
					torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
				for opt in self.optimizers:
					opt.step()
				for sch in self.schedulers:
					if hasattr(sch, 'step'):
						sch.step()
				# Update EMA weights after each optimizer step
				if self.ema_model is not None:
					with torch.no_grad():
						unwrapped = getattr(self.model, '_orig_mod', self.model)
						for ema_p, model_p in zip(self.ema_model.parameters(), unwrapped.parameters()):
							ema_p.data.mul_(self.ema_decay).add_(model_p.data, alpha=1.0 - self.ema_decay)
				total_iterations += 1
				if self.model_modify_iters is not None and self.model_modify_iters > 0:
					if total_iterations % self.model_modify_iters == 0:
						for fn in self.model_modify_fns:
							fn(self)
				pbar.set_postfix({'loss': total_loss.item() if hasattr(total_loss, 'item') else total_loss})
			# End of epoch: ALL ranks reduce train stats and evaluate the test set
			# (keeps them in sync), only rank 0 logs
			train_stats = self._finalize_train_stats(train_acc)
			self.log_tensorboard(epoch, train_stats)
			if self.rank == 0 and self.checkpoint_every and (epoch + 1) % self.checkpoint_every == 0 and epoch + 1 < self.num_epochs:
				self.save_checkpoint(epoch)

		print(f"Training complete: {self.num_epochs} epochs, {total_iterations} iterations.")
		# The last epoch was already evaluated and logged inside the loop
		if self.rank == 0:
			self.save_checkpoint(self.num_epochs-1)
			self.writer.flush()
			self.writer.close()

	def save_checkpoint(self, iteration):
		checkpoint = {
			'model_state_dict': self.model.state_dict(),
			'iteration': iteration
		}
		if self.save_optimizer_state:
			checkpoint['optimizer_state_dict'] = [opt.state_dict() for opt in self.optimizers]
		if self.ema_model is not None:
			checkpoint['ema_model_state_dict'] = self.ema_model.state_dict()
		path = os.path.join(self.checkpoint_dir, f'checkpoint_{iteration}.pt')
		torch.save(checkpoint, path)

	def _new_train_accumulator(self):
		return {'loss': torch.zeros((), dtype=torch.float64, device=self.device),
				'samples': torch.zeros((), dtype=torch.float64, device=self.device),
				'metrics': {}}

	@torch.no_grad()
	def _accumulate_train_stats(self, acc, outputs, targets, loss):
		"""Add one training batch's loss and metrics (sample-weighted) to the accumulator.

		Everything stays on the GPU, so this adds no host sync. Under Mixup/CutMix the
		targets are soft (B, C); metrics use the dominant label (argmax)."""
		if isinstance(outputs, dict) and 'logits' in outputs:
			outputs = outputs['logits']
		outputs = outputs.detach()
		hard_targets = targets.argmax(dim=-1) if targets.dim() > 1 else targets
		n = hard_targets.size(0)
		acc['loss'] += loss.detach().double() * n
		acc['samples'] += n
		for metric_fn in self.metrics:
			try:
				value, name = metric_fn(outputs, hard_targets)
			except TypeError:
				continue  # loader-based metric, cannot be accumulated per batch
			value = torch.as_tensor(value, dtype=torch.float64, device=self.device)
			if name not in acc['metrics']:
				acc['metrics'][name] = torch.zeros((), dtype=torch.float64, device=self.device)
			acc['metrics'][name] += value * n

	def _finalize_train_stats(self, acc):
		"""Turn summed train stats into epoch averages, summed over ranks in DDP."""
		names = list(acc['metrics'].keys())
		t = torch.stack([acc['loss'], acc['samples']] + [acc['metrics'][n] for n in names])
		if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
			dist.all_reduce(t, op=dist.ReduceOp.SUM)
		t = t.tolist()
		samples = max(t[1], 1.0)
		return {'total_loss': t[0] / samples,
				'metrics': {n: t[2 + i] / samples for i, n in enumerate(names)}}

	def log_tensorboard(self, iteration, train_stats=None):
		# All ranks run eval on their shard of the test loader and all-reduce the results;
		# only rank 0 writes to TensorBoard. Train stats are the running averages
		# accumulated during the epoch (no extra pass over the training set).

		# Log learning rate
		if self.rank == 0 and self.optimizers:
			lr = self.optimizers[0].param_groups[0]['lr']
			self.writer.add_scalar('learning_rate', lr, iteration)

		# Log metrics and loss on evaluation (test) data
		eval_metrics = self._compute_metrics_and_loss(self.test_loader)
		self.eval_history.append({'epoch': iteration, **eval_metrics})
		if self.rank == 0:
			for name, value in eval_metrics['metrics'].items():
				self.writer.add_scalar(f'eval/metric_{name}', value, iteration)
			self.writer.add_scalar('eval/total_loss', eval_metrics['total_loss'], iteration)
			print(f"[eval]  loss: {eval_metrics['total_loss']:.4f} "
				  + " ".join(f"{n}: {v:.4f}" for n, v in eval_metrics['metrics'].items()))

		# Log EMA metrics on test data (only when EMA is enabled)
		if self.ema_model is not None:
			ema_eval_metrics = self._compute_metrics_and_loss(self.test_loader, model=self.ema_model)
			if self.rank == 0:
				for name, value in ema_eval_metrics['metrics'].items():
					self.writer.add_scalar(f'eval_ema/metric_{name}', value, iteration)
				self.writer.add_scalar('eval_ema/total_loss', ema_eval_metrics['total_loss'], iteration)

		# Log running train loss and metrics accumulated over the epoch
		if train_stats is not None and self.rank == 0:
			for name, value in train_stats['metrics'].items():
				self.writer.add_scalar(f'train/metric_{name}', value, iteration)
			self.writer.add_scalar('train/total_loss', train_stats['total_loss'], iteration)
			print(f"[train] loss: {train_stats['total_loss']:.4f} "
				  + " ".join(f"{n}: {v:.4f}" for n, v in train_stats['metrics'].items()))

	def _compute_metrics_and_loss(self, loader, model=None):
		eval_model = model if model is not None else self.model
		# Unwrap DDP and torch.compile wrappers for clean eval
		eval_model = getattr(eval_model, 'module', eval_model)   # DDP
		eval_model = getattr(eval_model, '_orig_mod', eval_model) # torch.compile
		eval_model.eval()
		total_loss = 0.0
		total_batches = 0
		all_outputs = []
		all_targets = []
		metrics_results = {}
		with torch.no_grad():
			for batch in loader:
				inputs, targets = batch
				inputs = inputs.to(self.device)
				targets = targets.to(self.device)
				outputs = eval_model(inputs)
				batch_loss = 0.0
				for loss_fn, weight in self.loss_fns:
					batch_loss = batch_loss + weight * loss_fn(outputs, targets)
				total_loss += batch_loss.item() if hasattr(batch_loss, 'item') else float(batch_loss)
				total_batches += 1
				all_outputs.append(outputs.detach().cpu())
				all_targets.append(targets.detach().cpu())
		# Concatenate all outputs and targets
		total_samples = 0
		if all_outputs and all_targets:
			all_outputs = torch.cat(all_outputs, dim=0)
			all_targets = torch.cat(all_targets, dim=0)
			total_samples = all_targets.size(0)
		# Compute metrics using accumulated outputs and targets
		for metric_fn in self.metrics:
			try:
				value, name = metric_fn(all_outputs, all_targets)
			except TypeError:
				value, name = metric_fn(loader, eval_model)
			metrics_results[name] = float(value)
		# DDP: each rank evaluated its own shard of the loader; combine into global
		# values. Metrics are per-sample averages, so a sample-weighted mean of the
		# per-rank values is exact. Loss is averaged per batch.
		if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
			names = list(metrics_results.keys())
			packed = [total_loss, float(total_batches), float(total_samples)]
			packed += [float(metrics_results[n]) * total_samples for n in names]
			t = torch.tensor(packed, dtype=torch.float64, device=self.device)
			dist.all_reduce(t, op=dist.ReduceOp.SUM)
			t = t.tolist()
			total_loss, total_batches, total_samples = t[0], t[1], t[2]
			for i, n in enumerate(names):
				metrics_results[n] = t[3 + i] / max(total_samples, 1)
		avg_loss = total_loss / max(total_batches, 1)
		return {'total_loss': avg_loss, 'metrics': metrics_results}

	def evaluate(self):
		self.model.eval()
		with torch.no_grad():
			for metric_fn in self.metrics:
				value, name = metric_fn(self.test_loader, self.model)
				print(f"Metric [{name}]: {value}")



	def log_ldfa_cosine_similarity(self, epoch):
		for i, (name, module) in enumerate(self.model.named_modules()):
			if hasattr(module, "Q") and hasattr(module, "P") and hasattr(module, "weight"):
				QP = module.P @ module.Q
				W = module.weight
				# Flatten for cosine similarity
				QP_flat = QP.view(-1)
				W_flat = W.view(-1)
				cos_sim = F.cosine_similarity(QP_flat.unsqueeze(0), W_flat.unsqueeze(0)).item()
				# Log to TensorBoard
				self.writer.add_scalar(f"LDFA_CosineSimilarity/layer_{i}/{name}", cos_sim, epoch)