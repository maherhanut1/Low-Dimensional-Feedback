"""
Retina + ventral visual stream (VVS) CNN for grayscale CIFAR.

Port of AlexNet_cifar / AlexNet_AFA from the AFA repo (models/alexnet.py), with the same
architecture and layer indices:

    retina:     conv(in -> 32)  ReLU  conv(32 -> bottleneck)  ReLU
    vvs:        conv(bottleneck -> 32)  ReLU  conv(32 -> 32)  ReLU  conv(32 -> 32)  ReLU
    classifier: Linear(32*H*W -> 1024)  ReLU  Dropout  Linear(1024 -> num_classes)

All convs are kernel_size x kernel_size with 'same' padding, so H and W stay at the image size.

`bottleneck` sets the width of the retina output: a FORWARD bottleneck at the retina.

`feedback` sets how the error reaches the retina, to bottleneck only the BACKWARD pass:
    'bp'   : standard backprop through the retina -> VVS connection.
    'ldfa' : vvs[0] (the retina -> VVS connection) sends its error back through a rank
             `feedback_rank` pathway P @ Q (modules/bio_layers/LDFA_Conv2d.py).
    'dfa'  : the retina gets the error at the last VVS conv directly, through a rank
             `feedback_rank` pathway that bypasses the VVS (modules/bio_layers/DFA_Conv2d.py).

`other_conv_rank`: if set, every other conv layer is an LDFA conv with this rank (the
original AFA experiments used 32, i.e. full-rank learned feedback everywhere); if None
they use standard backprop. The classifier always uses standard backprop.
"""
import torch
import torch.nn as nn

from modules.bio_layers.LDFA_Conv2d import Conv2d as LDFA_Conv2d
from modules.bio_layers.DFA_Conv2d import Conv2d as DFA_Conv2d, ErrorTap


FEEDBACK_METHODS = ('bp', 'ldfa', 'dfa')


class RetinaVVSNet(nn.Module):
    def __init__(self,
                 input_channels: int = 1,
                 bottleneck: int = 32,
                 kernel_size: int = 9,
                 num_classes: int = 10,
                 dropout: float = 0.5,
                 image_size: int = 32,
                 feedback: str = 'bp',
                 feedback_rank: int = None,
                 other_conv_rank: int = None,
                 layer_config: dict = None) -> None:
        super().__init__()
        if feedback not in FEEDBACK_METHODS:
            raise ValueError(f"feedback must be one of {FEEDBACK_METHODS}, got {feedback!r}")
        if feedback != 'bp' and feedback_rank is None:
            raise ValueError(f"feedback={feedback!r} needs a feedback_rank")

        self.feedback = feedback
        pad = kernel_size // 2
        width = 32

        def conv(in_ch, out_ch):
            if other_conv_rank is None:
                return nn.Conv2d(in_ch, out_ch, kernel_size, padding=pad)
            return LDFA_Conv2d(in_ch, out_ch, kernel_size, rank=other_conv_rank, padding=pad,
                               layer_config=layer_config)

        # Error source for direct feedback: the error at the last VVS conv's output
        # (before its ReLU, as in the original kDPFA experiment)
        self.error_tap = ErrorTap() if feedback == 'dfa' else nn.Identity()

        if feedback == 'bp':
            retina_to_vvs = conv(bottleneck, width)
        elif feedback == 'ldfa':
            retina_to_vvs = LDFA_Conv2d(bottleneck, width, kernel_size, rank=feedback_rank, padding=pad,
                                        layer_config=layer_config)
        else:
            retina_to_vvs = DFA_Conv2d(bottleneck, width, kernel_size, rank=feedback_rank, padding=pad,
                                       error_source=self.error_tap, error_channels=width,
                                       layer_config=layer_config)

        self.retina = nn.Sequential(
            conv(input_channels, width),
            nn.ReLU(),
            conv(width, bottleneck),
            nn.ReLU(),
        )

        self.vvs = nn.Sequential(
            retina_to_vvs,
            nn.ReLU(),
            conv(width, width),
            nn.ReLU(),
            conv(width, width),
            nn.ReLU(),
        )

        self.classifier = nn.Sequential(
            nn.Linear(width * image_size * image_size, 1024),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.retina(x)
        x = self.vvs[:-1](x)
        x = self.error_tap(x)   # identity unless feedback == 'dfa'
        x = self.vvs[-1](x)
        x = torch.flatten(x, 1)
        return self.classifier(x)
