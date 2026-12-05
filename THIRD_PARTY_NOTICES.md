# Third-party notices

stemcut includes code adapted from the projects below. All are MIT licensed;
their copyright notices and the MIT license text are reproduced here as the
license requires.

| Project | Used for | Copyright |
| --- | --- | --- |
| [StemKit](https://github.com/danielravina/stemkit) | design reference; patched Mel-Band RoFormer (`src/stemcut/vendor/`), RoFormer inference loop, key detection | Copyright (c) 2026 Daniel Ravina |
| [Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training) | Mel-Band RoFormer model definition | Copyright (c) 2024 Roman Solovyev (ZFTurbo) |
| [BS-RoFormer](https://github.com/lucidrains/BS-RoFormer) | original BS/Mel-Band RoFormer implementation | Copyright (c) 2023 Phil Wang |

Runtime dependency, not vendored: [Demucs](https://github.com/adefossez/demucs)
(MIT, Copyright (c) Meta Platforms, Inc. and affiliates).

Model weights are downloaded at runtime, not shipped in this repository:
Demucs htdemucs / htdemucs_ft / htdemucs_6s (MIT, via the `adefossez/HTDemucs*`
Hugging Face repos) and the Mel-Band RoFormer vocals checkpoint by Kimberley
Jensen (MIT, `KimberleyJSN/melbandroformer`).

## MIT License (applies to each project above)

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
