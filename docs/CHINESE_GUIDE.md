# 中文快速使用说明

这不是单纯的 Notebook，而是一个可运行的项目目录。先看 README。实际提交前必须下载官方 CSV，使用 TensorFlow 训练并跑完全部真实 demo，再把结果放入报告。当前压缩包内的 example_evidence 是已真实执行的**模拟数据**的软件测试结果，不能当多伦多真实成绩。

1. Windows 装 Python 3.11，解压，在 VS Code 打开整个目录。按照 README 创建虚拟环境并安装 requirements.txt。
2. `python -m src.download` 下载官方数据。如网络失败，去 Toronto Open Data 下载 summary_stats CSV，放到 data/summary_stats.csv。
3. `python -m src.train --data data/summary_stats.csv --kind official --output artifacts/historical --delay 0` 训练三个实验。再将 output 改成 artifacts/delayed、delay 改成 180，训练第二组。
4. `python -m src.demo all --data data/summary_stats.csv --artifact artifacts/historical --output outputs/historical` 跑完整演示。打开 outputs/historical/dashboard.html。第二组同理。
5. `python -m pytest -q` 看全部测试。GitHub Actions 在上传到自己的 GitHub 仓库后自动执行，不能将本地结果说成 GitHub CI 已完成。

老师最关心的演示是 leakage：先预测某个历史测试日期，再故意修改该日期的未知目标值以及所有当时不可用的记录。重新运行同一个模型，正确预测不变；错误的 rolling 平均值则变化。注意不是密码安全问题，而是模型不能提前看到答案。对于公开数据延迟，180 天是保守模拟参数，不是真实发布时间的证据。训练、验证、测试切分也要考虑标签可用性。

代码地图：core.py 负责数据校验、特征、切分、标准化；train.py 负责训练、实验记录、模型选择；predict.py 独立加载模型并批量预测；monitor.py 负责阈值与告警；demo.py 将各个演示组合；report.py 生成可直接浏览的 HTML。tests 负责预防已知错误。监控和测试不是一回事。

演示时间按 docs/DEMO_GUIDE.md：18 分钟，其中约 13 分钟真实演示。讲数据泄漏和时间序列要用实际日期与输出，不要只背概念。报告草稿在 docs/FINAL_REPORT_DRAFT.md，需补真实数据结果和贡献说明。
