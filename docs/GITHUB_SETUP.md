# GitHub onboarding — completed on 2026-10-20

- Repository: https://github.com/DenisZheng/esp32s3-gesture-recognition
- Visibility: **Public**, explicitly approved by repository owner.
- Default branch: `main`; initial source/document history imported through GitHub connector.
- Actions: `.github/workflows/p0-ci.yml`, mandatory status context **`p0-contract`**, verified green on `main`.
- Active Ruleset: [Protect main](https://github.com/DenisZheng/esp32s3-gesture-recognition/rules/25458714). Direct API inspection confirmed target default branch, no bypass actors, deletion and non-fast-forward blocked, PR required, review-thread resolution, linear history, mandatory `p0-contract` with strict up-to-date checking, zero required human approvals.
- GitHub connector has admin/push access to this existing repository; **no ruleset administrative write action is available**, but owner completed setup via GitHub UI.

## 主分支与合并流程

`main` 是当前 34 类训练、评估和导出的入口。旧实验通过提交历史追溯，预发布权重按[发布标签和 SHA256](P2_HAGRID34_TRAINING.md)识别。

1. 从最新 `main` 创建临时分支，更新代码、测试和相应文档，不上传私有数据或模型。
2. 向 `main` 提交 PR。GitHub 要求分支跟上主线、`p0-contract` 通过、所有审阅讨论已解决。
3. 用 Squash 或 Rebase 合并，保持线性历史。确认远端主分支收到改动后，删除已合并的临时分支。
4. CI 检查代码和合成数据。训练、用途签核、量化与板卡结果需按[验收说明](ACCEPTANCE.md)分别提供证据。
5. Do not treat passing source CI as training, license, hardware or data acceptance.
