# Third-party notices

## VLN-CE

`src/habitat_extensions/measures.py` and `src/habitat_extensions/task.py` are adapted from
[VLN-CE](https://github.com/jacobkrantz/VLN-CE) and are distributed under its MIT License:

```text
MIT License

Copyright (c) 2020 Jacob Krantz, Erik Wijmans, Arjun Majumdar, Dhruv Batra,
Stefan Lee

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Habitat

The evaluation runs on [Habitat-Sim](https://github.com/facebookresearch/habitat-sim) and
[Habitat-Lab](https://github.com/facebookresearch/habitat-lab) (MIT License), which are installed
separately and not redistributed here.

## JanusVLN

The navigation prompt in `src/evaluation.py` is taken from
[JanusVLN](https://github.com/MIV-XJTU/JanusVLN), and `config/vln_r2r.yaml` closely follows its
R2R-CE evaluation configuration. Copyright in this material remains with the JanusVLN authors; it is
not covered by this repository's Apache License 2.0.

## Datasets and model

Matterport3D scenes, the R2R and RxR annotations and the VLN-CE episode files are not included in
this repository and are subject to their own licenses and terms of use.

The StageVLN model weights are not released yet. They are fine-tuned from
[Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache License 2.0), trained on renderings of
[Matterport3D](https://niessner.github.io/Matterport/) scenes, whose terms allow non-commercial
academic use only, and guided during training by features of
[VGGT-Ω](https://github.com/facebookresearch/vggt-omega), which has its own license. When released,
the weights will therefore be for non-commercial research use only and will not be covered by this
repository's Apache License 2.0.
