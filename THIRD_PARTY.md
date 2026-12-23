# 第三方资源与方法

本仓库包含评测工作台和适配代码。上游模型参考库、工具源码和检测器按需下载，不随本仓库提交。
使用外部资源时请查看各自的许可与数据说明。

## 指纹与协议

- [Dubias](https://github.com/Ikaleio/dubias/tree/567fb2bf8c381a30f5871a7311babc1530cb7492)
  提供数字挑战、参考库和检测器。工作台使用 [lmfpd 0.4.0](https://pypi.org/project/lmfpd/0.4.0/)。
  [MIT 许可](https://github.com/Ikaleio/dubias/blob/567fb2bf8c381a30f5871a7311babc1530cb7492/LICENSE)。
- [Tencent AI-Infra-Guard](https://github.com/Tencent/AI-Infra-Guard/tree/102c93d8ff0ccc8879497f3f69f29a2b80b3e739)
  提供 API Checker 的 A、C、D 模块。工作台将请求转给自身的传输层，在本地进程运行上游分析代码。
  [Apache-2.0](https://github.com/Tencent/AI-Infra-Guard/blob/102c93d8ff0ccc8879497f3f69f29a2b80b3e739/LICENSE)
  · [第三方声明](https://github.com/Tencent/AI-Infra-Guard/blob/102c93d8ff0ccc8879497f3f69f29a2b80b3e739/services/api_checker/THIRD_PARTY_NOTICES.md)。
- [PAMELA](https://arxiv.org/abs/2607.10252) 由 Tomas Bruckner 开发。
  [原始数据](https://doi.org/10.5281/zenodo.21278557)采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
  工作台读取 API Checker 生成的参考分布，按有效样本数与完整任务覆盖筛选，使用相同任务和语言单元计算平均 JSD。
  [参考数据处理说明](https://github.com/Tencent/AI-Infra-Guard/blob/102c93d8ff0ccc8879497f3f69f29a2b80b3e739/services/api_checker/pamela/reference/README.md)。

固定版本与 SHA-256 校验值见 [packs.py](model_benchmark/packs.py)。各次运行的报告保留使用的版本与校验值。

## 推理档位

[SWAP 论文](https://arxiv.org/abs/2611.35912)给出配对检验和顺序停止方法。
本项目在 [effort.py](model_benchmark/effort.py) 独立实现均匀混合统计量，并生成数位计算、Nim 和约束排列题。
单次检验的解释依赖零假设下的条件可交换性。挑选多个渠道或多组档位中最显著的结果需要额外的多重检验控制。

## 旧版可选工具

| 项目 | 上游许可 |
| --- | --- |
| [ModelTrace](https://github.com/xqy2006/ModelTrace/tree/6cd4a8ff0f3f4e49d6d6969dd2fbadfa1569fde2) | MIT |
| [meow](https://github.com/chen-006/meow-llm-detector/tree/dc608d5c097abf96575d5b34f49952ddbd27c281) | PolyForm Noncommercial，仅限符合其非商业条款的场景 |
| [Veridrop](https://github.com/canarybyte/veridrop/tree/e87ed92ae37250f87a6503b321c0bc7109618008) | AGPL-3.0 |
| [API-QuickCheck](https://github.com/som1ng/API-QuickCheck/tree/560575331ea75ab46fb0e64219f4fe757cdb46d4) | MIT |

旧版工具的安装方式和调用参数见 [community.py](model_benchmark/community.py)。
API-QuickCheck 额外需要 Node.js 18 或更高版本。Veridrop 使用独立的 uv 环境。
