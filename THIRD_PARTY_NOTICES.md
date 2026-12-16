# Third-party notices

The training code in `supermimic/` is adapted from
[PartyMimic revision `b8836053acb2f096477b896dd5231e498f073aa9`](https://github.com/Roboparty/PartyMimic/tree/b8836053acb2f096477b896dd5231e498f073aa9).
PartyMimic is used under its MIT License, reproduced below.

PartyMimic is derived from [BlinkMimic](https://github.com/fuyichen0725/blinkmimic) (Fuyi Chen, MIT License). Portions of PartyMimic's `src/partymimic/` and `tools/` come from
[supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) (Chong Zhang) and
[InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack) (Huy-Quang-Dao), used under their MIT Licenses,
reproduced below.

## PartyMimic

```
MIT License

Copyright (c) 2026 PartyMimic authors
Copyright (c) 2026 Fuyi Chen (BlinkMimic, from which this software is derived)
Copyright (c) 2026 Huy-Quang-Dao (InstantTrack, from which BlinkMimic is derived)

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

## InstantTrack

```
MIT License

Copyright (c) 2026 Huy-Quang-Dao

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

## supermimic_vibed

```
MIT License

Copyright (c) 2026 ETH Zurich, Chong Zhang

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

## Dependencies and data

The Python dependencies (mjlab, MuJoCo, MuJoCo Warp, NVIDIA Warp, PyTorch, matplotlib, Pillow) are installed from
their own distributions under their own licenses (Apache-2.0, BSD-3-Clause and others) and are not redistributed here.
The Unitree G1 meshes (BSD-3-Clause) are downloaded for retargeting by `supermimic/scripts/data/build_library.sh`.

The RP1 collision MJCF and the RP1H MJCF and meshes come from [PartyMimic at b8836053](https://github.com/Roboparty/PartyMimic/tree/b8836053acb2f096477b896dd5231e498f073aa9/assets).
The RP1 meshes under `supermimic/assets/rp1_28dof_mjlab/meshes/` come from [rp1_description at 19081d6](https://github.com/Roboparty/rp1_description/tree/19081d6f9fd5b613a304a7749f5886b30eb7a022/meshes).

The 56 kneeling and crawling clips and their RP1 retargets are downloaded from the same PartyMimic
revision under its MIT License and cached locally in `data/motions/g1/kneel_crawl/` and
`data/motions/rp1/kneel_crawl/`. The other motion
data are downloaded from their sources by `supermimic/scripts/data/build_library.sh`:

- LAFAN1 (Ubisoft La Forge), as the G1 retarget of
  [lvhaidong/LAFAN1_Retargeting_Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset):
  CC BY-NC-ND 4.0.
- BONES-SEED ([bones-studio/seed](https://huggingface.co/datasets/bones-studio/seed), gated):
  [BONES-SEED license](https://bones.studio/info/seed-license).
- KungfuAthlete ([LuluCao/KungfuAthleteBot](https://huggingface.co/datasets/LuluCao/KungfuAthleteBot),
  [NPCLEI/KungFuAthleteBot](https://github.com/NPCLEI/KungFuAthleteBot)): Apache-2.0.
- XtremeMotion, the curated motion subset linked from the README of
  [Perkins729/OmniXtreme](https://github.com/Perkins729/OmniXtreme): Apache-2.0, the license of that repository (the
  file carries no separate terms).
- MotionDecode ([CMRobot/MotionDecode](https://huggingface.co/datasets/CMRobot/MotionDecode), test sets only):
  non-commercial access terms.
- 100STYLE ([ianxmason.com/100style](https://www.ianxmason.com/100style/)), retargeted to RP1, in the training data
  of the RP1 + DH116S checkpoint only: CC BY 4.0 ("The 100STYLE Dataset - Ian Mason").

Files derived from these datasets (the videos in `docs/static/videos`, checkpoints, built motion libraries) are not
covered by this repository's MIT License and follow the licenses of the data they come from.
