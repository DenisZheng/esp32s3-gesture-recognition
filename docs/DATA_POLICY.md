# HaGRIDv2 34 类数据规则

数据用于非商业研究训练和评估。使用前核对[自定义许可](HAGRID_LICENSE_AUDIT.md)，保留真实的本地研究用途确认。原图、原始标注、主体标识、逐图决策及签核材料不得进入 Git 或公开 CI。

## 标签和框

类别以 [HaGRIDv2 固定版本](https://github.com/hukenovs/hagrid/blob/cade4dd4ba162832ef2b62b92d89d4d7a2dc2b75/constants.py)为准。[类别表](../configs/classes.json)和[来源策略](../configs/hagrid_v2_source_policy.json)按原名一一对应，不做别名合并。

| ID | 类别 | ID | 类别 |
| ---: | --- | ---: | --- |
| 0 | `grabbing` | 17 | `mute` |
| 1 | `grip` | 18 | `ok` |
| 2 | `holy` | 19 | `one` |
| 3 | `point` | 20 | `palm` |
| 4 | `call` | 21 | `peace` |
| 5 | `three3` | 22 | `peace_inverted` |
| 6 | `timeout` | 23 | `rock` |
| 7 | `xsign` | 24 | `stop` |
| 8 | `hand_heart` | 25 | `stop_inverted` |
| 9 | `hand_heart2` | 26 | `three` |
| 10 | `little_finger` | 27 | `three2` |
| 11 | `middle_finger` | 28 | `two_up` |
| 12 | `take_picture` | 29 | `two_up_inverted` |
| 13 | `dislike` | 30 | `three_gun` |
| 14 | `fist` | 31 | `thumb_index` |
| 15 | `four` | 32 | `thumb_index2` |
| 16 | `like` | 33 | `no_gesture` |

1. 普通手势使用 `bboxes` 和 `labels`。同帧不同手势分别保留。例如 `peace` 和 `no_gesture` 同时出现时，写入 21、33 两行。
2. `holy`、`timeout`、`xsign`、`hand_heart`、`hand_heart2`、`take_picture`、`thumb_index2` 使用 `united_bbox` 和 `united_label`。一组手势一个联合框，不再重复输出参与组合的单手框。
3. 从归一化左上角 `x,y,w,h` 转到 YOLO 中心坐标。框和标签数不一致、缺少来源标签、出现未知类别、框越界或组合字段与来源不符时，整条记录不入选。
4. `no_gesture` 是可见手的前景类。空画面 `no_hand` 不产生标签，构建器不会把缺标图片自动当成背景。空画面误触发需要单独采集和统计。

## 划分和文件核对

- 保留原始 train / val / test。构建前检查所有来源的 `user_id`。同一主体跨划分时，按 train 优先于 val、val 优先于 test 的顺序保留。最终主体集合必须互斥。
- 按图片字节 SHA256 去重。抽样模式按来源和划分限制数量；全量模式保留所有通过筛选的样本。每个来源在三个划分中均须有有效图。
- 构建器写出 `dataset.yaml`、`manifest.aggregate.json` 和 `manifest.private.json`。核对逐图、逐标签哈希和划分数量；训练入口另核对 YAML 哈希与类别顺序。QA 改写签核状态时，清单哈希也会改变。
- 训练和无标签校准只用 train。选轮次、调阈值、比较量化方案用 val。冻结配置后再做独立 test。

[构建与人工审核](P2_HAGRID34_TRAINING.md) · [私有目录](../data/README.md)
