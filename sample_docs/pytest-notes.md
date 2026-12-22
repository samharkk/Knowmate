# pytest 笔记

## fixture

fixture 用来提供测试依赖（临时目录、测试数据、假对象等），用 `yield` 可以在测试结束后做 teardown 清理。

## monkeypatch

monkeypatch 用于临时修改环境变量、对象属性或函数，测试结束后自动恢复。常用 `monkeypatch.setenv`、`monkeypatch.setattr`。

## 参数化

`@pytest.mark.parametrize` 可以用多组输入复用同一个测试函数。

## 自定义 marker

自定义 marker（例如 integration）需要在 pytest.ini 的 markers 中注册，运行时用 `-m integration` 选择只跑这类测试，或用 `-m "not integration"` 排除。

## 临时目录

内置 fixture `tmp_path` 为每个测试提供独立的临时目录。
