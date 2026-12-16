# 本地数据目录

这里只提交本说明。原图、标注、私有清单、签核和审核包全部留在 Git 之外。

```text
data/
  raw/                          授权的 HaGRIDv2 原图及 JSON，也可从外部挂载
  processed/hagrid34-v2-512/    dataset.yaml、两个 manifest、images 和 labels
  reviews/                      许可确认、抽检包和研究用途签核
```

完整模型使用 34 个图片目录和 102 份划分标注。用 [P1 数据工具](../docs/P1_DATA_TOOLING.md)核对本地布局，按[训练手册](../docs/P2_HAGRID34_TRAINING.md)构建。若使用软链接，宿主机和容器都要能访问其目标。测试集不参与训练、选模、校准或阈值选择。
