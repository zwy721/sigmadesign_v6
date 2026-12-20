Vina 环境为 Python 3.9.25，启动时不支持 hashlib.file_digest。已改成对相同文件字节执行 hashlib.sha256，未更换解释器、依赖、输入、评分引擎或参数。故障时没有生成任何 local 或 dock 记录，续跑沿用原计划与复用对照。
