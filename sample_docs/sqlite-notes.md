# SQLite 笔记

## 特点

SQLite 是嵌入式数据库，整个库就是一个本地文件，不需要单独的服务器进程，适合小型应用和本地原型。它不适合高并发写入的场景。

## WAL 模式

开启 WAL（Write-Ahead Logging）模式：`PRAGMA journal_mode=WAL;`，可以提高并发读写性能，读操作不会被写操作阻塞。

## 使用要点

- 用索引加速查询，主键自带索引。
- Python 标准库里直接有 `sqlite3`，不需要额外安装。
- 设置 `conn.row_factory = sqlite3.Row` 后，查询结果可以按列名访问，像字典一样。
- 写操作结束后记得 commit，用完连接记得 close。
