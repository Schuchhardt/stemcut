# Vendored model code: Mel-Band RoFormer

Copied from [StemKit](https://github.com/danielravina/stemkit) (`python/vendor/`, MIT),
which in turn patched the model definitions from
[Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training)
(MIT), built on [lucidrains' BS-RoFormer](https://github.com/lucidrains/BS-RoFormer) (MIT).
License texts are in [`THIRD_PARTY_NOTICES.md`](../../../../THIRD_PARTY_NOTICES.md).

## Patches inherited from StemKit (Apple Silicon / MPS)

- complex mask math is done in real/imag components — MPS does not support
  complex `scatter_add_` or reliable complex multiply
- `torch.istft` is replaced with a manual overlap-add (`aten::unfold_backward`
  is not implemented on MPS)
- STFT and band-split run in fp32 (fp16 accumulation overflows on loud
  material); the attention stack can run in fp16 for speed
- the mel filter bank is precomputed (`mel_bank_44100_2048_60.npy`) so
  librosa is not a runtime dependency

## Patches added by stemcut

- package-relative imports (`from .attend import Attend`) and the mel bank is
  loaded from this folder
- `attend.py` calls `F.scaled_dot_product_attention` directly instead of the
  deprecated `torch.backends.cuda.sdp_kernel` context, and no longer prints to
  stdout (it would corrupt `--json` output); the `packaging` dependency is gone
