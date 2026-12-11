# Attribution and license status

The model is inspired by Zihao Zhang, Stefan Zohren and Stephen Roberts,
**DeepLOB: Deep Convolutional Neural Networks for Limit Order Books**,
IEEE Transactions on Signal Processing, 2019.
[Paper](https://arxiv.org/abs/1808.03668),
[DOI](https://doi.org/10.1109/TSP.2019.2907260).

This project's selected model is an adaptation for contract order books, with
a presence-mask input channel and five three-class horizon outputs. It does
not claim to invent DeepLOB or reproduce the paper's equity-market benchmarks.
No figures, benchmark data or pretrained weights from the paper's authors are
redistributed in this package.

NumPy and PyTorch are installed separately and retain their respective
licenses. Their source and binary distributions are not vendored here.

No open-source license has been selected for this project's own code. This
portfolio snapshot does not assert an MIT, Apache or other open-source grant.
The paper citation does not itself license this implementation or its
dependencies.

Only selected source, synthetic demo helpers and aggregate numerical evidence
are included. Private raw recordings, historical trained weights, live
operating applications and trading logic are outside this package.
