# FastAPI 笔记

## 基本特点

FastAPI 基于 Python 类型注解，能自动校验请求参数并自动生成 OpenAPI 文档，启动后访问 `/docs` 即可看到交互式接口文档。

## 常用写法

- 用 `@app.get`、`@app.post`、`@app.delete` 定义路由。
- 用 Pydantic `BaseModel` 定义请求体和响应体，自动完成校验与序列化。
- 文件上传用 `UploadFile` 配合 `File`。
- 异步接口用 `async def`。

## 启动

开发时用 `uvicorn app.main:app --reload` 启动。
