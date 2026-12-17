# 模型权重

权重体积大（单个 168~196 MB），不进版本库，放在 **Releases** 里下载。

## 需要哪几个

| 文件 | 体积 | 放进哪里 | 必需 |
|---|---|---|---|
| `isnet5.onnx` | 168 MB | `models/HandwritingEraser/isnet5.onnx` | **必需**（手写分割） |
| `big-lama.pt` | 196 MB | `models/lama/big-lama.pt` | 可选（只有 `--inpaint lama` 用到） |

## 下载地址

在本项目的 Releases 页面，找最新版本的 Assets：

```
https://github.com/<你的账号>/exam-cleaner/releases/latest
```

## 校验

下载后核对 SHA256，不一致说明文件损坏或被替换：

```
647d81f8bdf0d706446fff07ecfc3c7b0d559f25139a4d3387401a7eafdfa01a  isnet5.onnx
344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9  big-lama.pt
```

Windows 上核对：

```powershell
Get-FileHash models\HandwritingEraser\isnet5.onnx -Algorithm SHA256
```

macOS / Linux：

```bash
sha256sum models/HandwritingEraser/isnet5.onnx
```

## 为什么不做成 Git LFS

一个 168 MB 的权重，公开仓库用 LFS 后每月免费流量额度（1 GB）只够被下载 6 次，
很快就超配额并冻结；Release 附件单文件上限 2 GB、没有总量限制，更适合分发二进制。

## 权重从哪来

`isnet5.onnx` 由 [DIS / IS-Net](https://github.com/xuebinqin/DIS)（Apache-2.0）导出，
`big-lama.pt` 来自 [LaMa](https://github.com/advimman/lama)（Apache-2.0）。
再分发时请保留 `NOTICE` 中的来源声明。
