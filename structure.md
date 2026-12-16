# 从视频请求到下载

```mermaid
flowchart LR
  C[客户端] --> R[Router]
  R --> S[工作流池的 Service]
  S <--> P[(PostgreSQL)]
  S --> E[配对的 Executor]
  E --> G[GPU 推理进程]
  S <--> V[(共享读写卷)]
  G --> V
  M[(只读模型卷)] --> G
  S -. 可选 .-> H[提示词增强服务]
```

1. Router 根据请求中的工作流和素材类型选择池。每个池只接受其负责的生成任务。查询与下载使用共享的任务记录和文件。
2. Service 的 API 校验参数、写入任务和输入暂存文件，返回任务 ID。预处理进程解析素材并按配置改写提示词。
3. 调度器通过租约领取就绪任务，调用配对的 Executor。Executor 启动 GPU 工作进程执行对应的推理流水线。
4. 任务完成后，客户端轮询获得 MP4 地址。Service 对外提供下载，维护进程清理过期任务和文件。

## 进程与目录

| 代码 | 责任 |
|---|---|
| [app](app/) | 配置、任务生命周期、数据库存储、工作流定义与单机入口 |
| [phanmovie_router](phanmovie_router/) | HTTP 转发、工作流选择与共享协议 |
| [phanmovie_service](phanmovie_service/) | V3 API、素材处理、提示词增强、调度、访问日志 |
| [phanmovie_executor](phanmovie_executor/) | 任务执行、工作进程、模型模块与推理流水线 |

## 存储边界

所有副本应使用一致的数据库和输出目录挂载路径。任务工作目录可能包含输入文本、暂存素材和执行参数。任务保留期内，数据库与输出目录均应限制访问。访问日志可能包含客户端地址、路径和查询参数，避免在 URL 中传递凭据。

`PHANMOVIE_ARCHIVE_REQUESTS` 默认关闭。显式开启后，系统会在 `_request_archive` 下按日期和任务 ID 额外保存输入及改写记录。该归档与任务分开清理，不应用作公开下载目录。详情见[配置说明](env.md)。
