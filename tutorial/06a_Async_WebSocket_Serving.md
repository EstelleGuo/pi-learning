# 第6.5课：异步与 WebSocket 服务化（结合 `serve_policy.py`）

## 学习目标
- 理解 `async/await` 在本项目里解决了什么问题
- 理解 WebSocket 在策略推理服务中的请求/响应流程
- 看懂为什么 `scripts/serve_policy.py` 要这样组织
## 0. 协程 事件循环 任务
协程是可以暂停运行和恢复运行的函数，`import asyncio`之后由`async def`定义，当他执行时不会真执行里面的代码，而是返回一个协程对象，在执行协程对象时才执行里面的代码，类似于生成器函数和生成器的关系。
```python
import asyncio

async def coroutine_function():
return 'This is a coroutine function'

print(coroutine_function())
```
输出 `<coroutine object coroutine_function at 0x10130b3d0>`

当出现`await`时就会暂停运行让出控制权，等`await`后的东西完成了再请求控制权回来恢复运行，拥有控制权的协程可以运行，没有控制权的只能等待。

协程暂停运行了，cpu要去干吗？这就来到了事件循环。
事件循环用来调度协程运行，他握着控制权，做三件事：
1. 检查协程：检查有没有可以执行的协程
2. 让出控制：将控制权传递给可以执行的协程
3. 等待协程：等当前协程暂停或运行完成，放开控制权给自己，又回到第一步

事件循环怎么知道哪些协程可以执行哪些协程不能执行？这就来到了任务。
任务是对协程的封装。除了包含协程本身，还包含协程的状态（等待执行、正在运行、已完成等）。只要一个协程被包装成任务了，它就会被事件循环调度执行。

改写下面代码：
```python
from time import sleep, perf_counter

def fetch_url(url):
    print('Fetching the URL')
    sleep(1)
    print('Finished fetching')
    return 'url_content'

def read_file(filepath):
    print('Reading the file')
    sleep(1)
    print('Finished reading')
    return 'file_content'

def main():
    url = 'example.com'
    filepath = 'example.txt'
    fetch_result = fetch_url(url)
    read_result = read_file(filepath)

if __name__ == '__main__':
    start_time = perf_counter()
    main()
    end_time = perf_counter()
    print(f'Time taken: {end_time-start_time:.2f} seconds')
```
输出
```bash
Fetching the url
Finished fetching
Reading the file
Finished reading
Time taken: 2.01 seconds
```
步骤如下：
1. 定义协程函数
2. 包装协程为任务
3. 建立事件循环

```python
from time import sleep, perf_counter
import asyncio

async def fetch_url(url):
    print('Fetching the URL')
    # await sleep(1)  # sleep不需要cpu，可以用await暂停当前协程
    await asyncio.sleep(1)  # 需要让后面的东西在暂停后还能重新运行，需要变成协程。
    # 表示当前协程会暂停运行，等到完成它后面的东西才会恢复运行。
    # 如果await后面是一个协程会直接执行该协程
    # 获取await后面的东西的结果，不过这里sleep不会返回结果，就让task1和task2返回结果就可以了
    print('Finished fetching')
    return 'url_content'

async def read_file(filepath):
    print('Reading the file')
    await asyncio.sleep(1)
    print('Finished reading')
    return 'file_content'

async def main():  # await只能出现在协程函数中，如果想在里面使用await他也要加async
    url = 'example.com'
    filepath = 'example.txt'
    task1 = asyncio.create_task(fetch_url(url))
    task2 = ayncio.create_task(read_file(file_path))
    fetch_result = await task1
    read_result = await task2

if __name__ == '__main__':
    start_time = perf_counter()
    asyncio.run(main())  # run接受一个协程作为输入，然后创建事件循环，将接收到的这个协程放入事件循环中
    end_time = perf_counter()
    print(f'Time taken: {end_time-start_time:.2f} seconds')
```
输出
```
Fetching the URL
Reading the file
Finished fetching
FInished reading
Time taken: 1.00 seconds
```

将协程包装成任务有两种方法：
手动：先用一个语句创建task（这样可以检查task有没有完成或对task做更多操作）再用另一个语句获取执行结果，如上
自动：一个语句接受协程后直接返回执行结果，`asyncio.gather`和`asyncio.as_completed`可以直接得到协程结果。
`asyncio.gather`接受多个协程，然后返回一个协程，使用await可以得到结果的列表，结果的顺序和协程传入顺序一样。
```python
from time import sleep, perf_counter
import asyncio

async def fetch_url(url):
    print('Fetching the URL')
    await asyncio.sleep(1)  
    print('Finished fetching')
    return 'url_content'

async def read_file(filepath):
    print('Reading the file')
    await asyncio.sleep(1)
    print('Finished reading')
    return 'file_content'

async def main():  
    url = 'example.com'
    filepath = 'example.txt'
    results = await asyncio.gather(fetch_url(url), read_file(filepath))  # 接受多个协程，然后返回一个协程，使用await可以得到结果的列表，结果的顺序和协程传入顺序一样。

if __name__ == '__main__':
    start_time = perf_counter()
    asyncio.run(main())  
    end_time = perf_counter()
    print(f'Time taken: {end_time-start_time:.2f} seconds')
```
输出
```bash
Fetching the URL
Reading the file
Finished fetching
FInished reading
['url_content', 'file_content']
Time taken: 1.00 seconds
```
`as_completed`接受一个包含协程的可迭代对象，返回一个迭代器，迭代器会按协程完成的顺序依次生成已完成的协程。使用`await`可以获得已完成的协程结果。特点是：不会等所有协程都完成才返回，而是一有协程处理完成就返回结果。
```python
async def main():  
    url = 'example.com'
    filepath = 'example.txt'
    results = asyncio.as_completed([fetch_url(url), read_file(filepath)])
    for result in results:
        print(await result)
```
`asyncio`只实现了TCP，UDP这些底层的协议，在实际的IO操作中会用到其它基于它的异步库。网络连接使用`aiohttp`库，文件使用`aiofiles`。
```python
from time import sleep, perf_counter
import asyncio
import aiohttp
import aiofiles

async def fetch_url(url):
    async with aiohttp.ClientSession() as session:
        async with session.get(url) as response:
            return await response.text()

async def read_file(filepath):
    async with aiofiles.open(filepath, 'r') as f:
        return await f.read()

def foo(*args):
    sleep(1)
    return 'foo'
async def main():  
    url = 'https://jsonplaceholder.typicode.com/posts'
    filepath = 'example.txt'
    results = asyncio.as_completed([fetch_url(url), read_file(filepath), asyncio.to_thread(foo,1,2,3)])
    for result in results:
        print(await result)

if __name__ == '__main__':
    start_time = perf_counter()
    asyncio.run(main())  
    end_time = perf_counter()
    print(f'Time taken: {end_time-start_time:.2f} seconds')
```
## 1. 入口脚本：从命令行到服务启动

入口是 `scripts/serve_policy.py`。

```bash
uv run scripts/serve_policy.py --env libero --port 8000
```

脚本做了 4 件事：
1. 解析参数（`tyro.cli(Args)`）
2. 创建 policy（默认 checkpoint 或指定 checkpoint）
3. 可选包一层 `PolicyRecorder`
4. 启动 `WebsocketPolicyServer(...).serve_forever()`

代码位置：`scripts/serve_policy.py:96`

## 2. 配置：为什么先有 `Args` / `Checkpoint` / `Default`

`scripts/serve_policy.py` 用 dataclass 表达启动配置：
- `Args.env`：按环境选默认模型（ALOHA/LIBERO/DROID）
- `Args.policy`：可显式给 checkpoint（`config + dir`）
- `Args.default_prompt`：推理时缺 prompt 的兜底

这样设计的好处：
- CLI 参数和 Python 类型一一对应
- 默认策略与自定义 checkpoint 共用同一套启动流程

## 3. 数据加载（推理服务视角）

这个脚本本身不负责训练数据加载；它处理的是“在线推理请求数据”：
- 客户端把观测 `obs` 发到服务端
- 服务端调用 `policy.infer(obs)`
- 返回动作 `actions`

也就是“请求数据流”替代了“训练 DataLoader 数据流”。

## 4. transforms 在服务里的位置

`create_trained_policy(...)` 会把推理所需 transforms 组装进 `Policy`：
- 输入链：`repack -> InjectDefaultPrompt -> data inputs -> Normalize -> model inputs`
- 输出链：`model outputs -> Unnormalize -> data outputs -> repack outputs`

所以 `serve_policy.py` 不手写 transform 细节，只做“装配 + 启动”。

## 5. 模型调用在服务中的位置

`WebsocketPolicyServer` 每次收到请求后调用：
- `action = self._policy.infer(obs)`

模型和 transforms 的复杂性都封装在 `Policy` 内，服务层只管协议与生命周期。

代码位置：`src/openpi/serving/websocket_policy_server.py:61`

## 6. WebSocket 请求/响应主流程

`src/openpi/serving/websocket_policy_server.py` 的 `_handler` 流程：

1. 连接建立后先发送 `metadata`
2. 循环接收一帧消息（`await websocket.recv()`）
3. 解包观测（msgpack + numpy）
4. 调 `policy.infer(obs)`
5. 附加 `server_timing`
6. 打包并回发（`await websocket.send(...)`）

这就是一个典型的在线推理 RPC 循环。

## 7. 为什么这里必须用异步（`async/await`）

关键原因：网络收发是 IO 等待。

- `await websocket.recv()`：等待客户端消息
- `await websocket.send(...)`：等待网络发送完成

如果用同步阻塞写法，一个连接等待时会卡住线程；
用 async 后，等待期间事件循环可以处理其他连接，并发能力明显更好。

## 8. 为什么 `serve_policy.py` 这样写

### 8.1 先创建 policy，再创建 server

```python
policy = create_policy(args)
server = WebsocketPolicyServer(policy=policy, ...)
```

原因：server 只负责网络协议，不负责模型装配。职责清晰、可替换。

### 8.2 记录模式要“替换 policy 对象”

```python
if args.record:
    policy = PolicyRecorder(policy, "policy_records")
```

原因：`PolicyRecorder` 是包装器，server 必须拿到“包装后的 policy”，每次 `infer` 才会自动落盘。

### 8.3 `policy_metadata` 提前取

```python
policy_metadata = policy.metadata
```

原因：连接建立后 server 会先把 metadata 发给客户端，便于客户端在首包就知道模型参数与能力。

## 9. 健康检查为什么放在 server 层

`_health_check` 对 `/healthz` 直接返回 200：
- 便于容器/进程探活
- 不走模型推理路径，检查更轻更稳

代码位置：`src/openpi/serving/websocket_policy_server.py:86`

## 10. 复习速记（30 秒）

- `serve_policy.py`：负责“选模型 + 组装 policy + 启服务”
- `WebsocketPolicyServer`：负责“收包/发包/连接管理/健康检查”
- `Policy.infer`：负责“transform + 模型 + 后处理”
- `async` 用在网络 IO 等待点，不是为了替代模型计算

## 11. 最小可运行命令

默认环境策略（LIBERO）：

```bash
uv run scripts/serve_policy.py --env libero --port 8000
```

## 12. 代码点讲解：`msgpack_numpy.Packer()` 做了什么

对应代码：`src/openpi/serving/websocket_policy_server.py:50`

```python
packer = msgpack_numpy.Packer()
await websocket.send(packer.pack(self._metadata))
obs = msgpack_numpy.unpackb(await websocket.recv())
await websocket.send(packer.pack(action))
```

它做的事：
- `pack`：把 Python 对象（尤其是 `numpy.ndarray`）编码成二进制 bytes
- `unpackb`：把 bytes 还原成 Python/numpy 对象

为什么有必要：
- WebSocket 传输的是帧（文本/二进制），不能直接传 Python 内存对象
- 推理请求里有数组（图像、状态、动作），用 JSON 会变大、变慢、易丢 dtype 语义
- `msgpack + numpy` 兼顾体积、速度和类型保真

一句话：`Packer` 是服务端和客户端之间的“数据翻译器”。

## 13. 代码点讲解：`async with _server.serve(...)` 用法

对应代码：`src/openpi/serving/websocket_policy_server.py:38-46`

```python
async with _server.serve(
    self._handler,
    self._host,
    self._port,
    compression=None,
    max_size=None,
    process_request=_health_check,
) as server:
    await server.serve_forever()
```

拆解：

1. `async with _server.serve(...) as server`
- 创建并启动 WebSocket 监听器
- 退出 `with` 时自动释放资源（关闭监听和连接）

2. `await server.serve_forever()`
- 让服务持续运行，处理连接和消息
- 直到进程退出或任务被取消

参数为什么这么配：
- `self._handler`：每个连接都交给这个协程处理
- `compression=None`：关闭压缩，减少 CPU 压缩开销
- `max_size=None`：不限制消息大小，便于传较大观测数据
- `process_request=_health_check`：在升级为 websocket 前先处理 `/healthz` 探活

一句话：这是“安全托管生命周期 + 持续服务”的标准 async server 写法。

指定 checkpoint：

```bash
uv run scripts/serve_policy.py \
  --policy.config pi05_libero \
  --policy.dir checkpoints/pi05_libero/my_exp/10000 \
  --port 8000
```

开启记录：

```bash
uv run scripts/serve_policy.py --env libero --record --port 8000
```
