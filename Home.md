# Slothy Wiki

**Slothy（思洛）** is a local-first adaptive personal agent for the desktop. It runs an Electron shell with a local FastAPI + LangGraph service, keeps conversations, long-term memories, profiles, and artifacts in local SQLite, and needs no cloud account.

**Slothy（思洛）** 是一个桌面端的本地优先自适应个人智能体：由 Electron 原生外壳与运行在本机的 FastAPI + LangGraph 服务组成，会话、长期记忆、用户画像和产物都保存在本地 SQLite，不依赖云端账号。

[Repository](https://github.com/Mzys521/slothy) · [README](https://github.com/Mzys521/slothy/blob/main/README.md) · [README 中文](https://github.com/Mzys521/slothy/blob/main/README.zh-CN.md) · [Architecture](https://github.com/Mzys521/slothy/blob/main/docs/architecture.md) · [更新日志](https://github.com/Mzys521/slothy/blob/main/CHANGELOG.md)

---

## Design Notes · 设计文档

| Note / 文档 | English | 中文 | Status |
| --- | --- | --- | --- |
| Long-Term Memory Forgetting Algorithm<br>长期记忆遗忘算法 | [Read](Long-Term-Memory-Forgetting-Algorithm) | [阅读](Long-Term-Memory-Forgetting-Algorithm-zh-CN) | Preliminary design |

---

## At a Glance · 核心结论

Memory frequency is compressed through a bounded rational saturation function, so each memory's weight is computed independently of every other memory:

记忆频率通过有界有理饱和函数进行压缩，因此每条记忆的权重都可以独立计算，不依赖其他记忆：

$$
w_i^{(\mathrm{freq})}=\frac{f_i}{f_i+c}\qquad(c>0,\ f_i\geq0)
$$

With $c$ the half-saturation constant, weights stay in $[0,1)$ and the marginal contribution of repeated occurrences diminishes. A memory is a forgetting *candidate* when $w_i^{(\mathrm{freq})}\leq\Delta$ — never an automatic deletion.

其中 $c$ 为半饱和常数，权重始终处于 $[0,1)$ 区间，重复出现的边际贡献逐渐下降。当 $w_i^{(\mathrm{freq})}\leq\Delta$ 时，记忆仅被标记为遗忘**候选对象**，而不会被自动删除。

---

*Slothy Wiki · 2026-11-10*
