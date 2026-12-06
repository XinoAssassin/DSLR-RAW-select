# DSLR-RAW-select 架构与实施总体规划（定稿）

## 1. 项目目标与分层架构

### 1.1 核心定位
从头构建一个稳固、通用、可扩展的 **RAW 图像与 AI 引擎底座（Engine Base）**，彻底摆脱早期测量脚本阶段（`tools/`）的历史包袱。所有业务功能作为解耦的**可插拔模块（Verticals）**运行在同一套引擎底座与数据库之上：

- **通用引擎底座（Engine Base）**：负责多相机 RAW 资产追踪（兼容 Lightroom `ARW → DNG` 无损转换全生命周期）、ExifTool 常驻元数据读取、分级固态池缓存生成、Adobe RGB / sRGB 色彩管理、LibRaw 多进程半解池、可插拔 `Stage` 调度、独立 CUDA 推理服务（`rawselect-ml`）、持久化任务队列以及 FastAPI 接口层。
- **业务模块 1（M1–M3 首发落地）—— 废片自动识别与极速清理**：
  - 核心靶点：**没对上焦（含主体糊、背景/衣服锐）** 与 **快门速度不够导致的运动模糊 / 手抖糊**，同时整合**同人脸跨帧锐度对比**、**相机原始预览曝光偏差**、**人像眨眼检测**与**连拍近似去重**。
  - 严格防止把“大光圈浅景深背景虚化好片”或“暗光高感好片”误判为糊片。
- **业务模块 2（M4 后续平滑扩展）—— Excire 级全库智能检索**：
  - 在同一套 `Stage` 与 `pgvector` 向量库上按需挂载：**SigLIP 2 中英自然语言语义搜图**、**InsightFace (ArcFace) 人脸聚类与人物检索**、**GeoNames 离线中英地名与 GPS 地理检索**。

### 1.2 明确裁剪掉的历史包袱与非目标
- **不搬运已搁置实验代码**：`activelearn.py`（品味排序器）与 `Keypoint R-CNN`（路人检测）不进入新引擎核心。
- **不处理视频**：完全忽略 `.MOV` / `.MP4` 等视频文件，只管理 RAW 摄影资产。
- **不做 RAW 调色（砍掉原 M5）**：精修与调色继续使用 macOS 原生照片 App、像素蛋糕或 Lightroom Classic；本系统仅提供准确的 **Adobe RGB / sRGB 基础 ICC 色彩管理显示** 用于初筛判断。
- **不做重度跨端打包与冗余推理后端**：前期算力专注 **NVIDIA CUDA**（砍掉 TensorRT 转换维护；macOS 本地 Core ML 留作远期按需评估）；使用 **FastAPI (HTTP/JSON + 二进制流 + SSE)** 替代 gRPC/`proto/`；前期采用 **高性能 Web 审片台** 跨 Windows/macOS 使用，不搞内嵌数 GB PyTorch 的桌面端公证打包。

---

## 2. 实测硬件、网络与路径基线

### 2.1 硬件与运行环境
| 节点 | 角色定位 | CPU / 内存 | GPU / 加速 | 存储与网络 |
|---|---|---|---|---|
| **TrueNAS SCALE (`Xino-NAS`, `192.168.2.33`)** | **核心常驻宿主**：运行全部容器服务（DB、队列、API/Web、Worker、CUDA ML） | AMD Ryzen 7 5800（8C / 16T），62 GiB RAM | **NVIDIA RTX 3060 Ti 8 GB**（`sm_86`，驱动 `580.x`，Docker `default-runtime: nvidia` 已就绪） | `data/Pictures/DSLR`（1.56 TB，`recordsize=2M`）；`highspeed` NVMe 固态池（~2.59 TB 可用）；10 GbE 万兆互联 |
| **Windows 工作站** | **主力初筛终端** + 可选远程大算力加速节点 | AMD Ryzen 9 7950X3D（16C / 32T，AVX-512），48 GB DDR5 | **NVIDIA RTX 5080 16 GB**（`sm_120`，CUDA 12.8+，nvJPEG） | 浏览器直连 TrueNAS Web 审片台；遇数千张急活可一键拉起同款 `rawselect-ml` 容器充当远程算力节点 |
| **macOS 终端** | 后期修图终端（照片 App / 像素蛋糕 / Lightroom）+ 随时看片 | Apple Silicon | 浏览器色彩管理直连 | 10 GbE / 局域网访问 TrueNAS |

### 2.2 极简统一路径模型（零 `volumes` 表、零客户端路径配置）
- 依托 **10 GbE 万兆互联**，所有历史与新拍 RAW 统一存放在 TrueNAS `/mnt/data/Pictures/DSLR` 下管理。
- 数据库内一律只存储相对于该根目录的 **POSIX 相对路径**（例如 `rel_dir = "2025/2025-05-17"`，`stem = "_NJS0001"`）。
- 服务端与 Worker 容器固定挂载 `/mnt/data/Pictures/DSLR` 到 `/media/dslr`，Web 端通过照片 ID 请求图片流，**客户端零路径配置**。
- 唯一需要本机路径前缀的地方是可选的 **Lightroom Classic `.lrplugin` 插件**（在插件设置里填一行本机挂载前缀如 `P:\DSLR` 或 `/Volumes/Pictures/DSLR`，用于匹配 `.lrcat` 内的文件路径）。

---

## 3. TrueNAS `highspeed` ZFS Dataset 多挂载点规划

在 `highspeed` NVMe 固态池下创建父级 Dataset `highspeed/rawselect`（统一设置 `compression=lz4`、`atime=off`），并按不同数据的 I/O 块大小特征拆分为 **5 个独立子 Dataset**：

| ZFS Dataset | 推荐 `recordsize` | 容器内挂载点 | 存储内容与尺寸特征 | ZFS 自动快照 |
|---|---|---|---|---|
| `highspeed/rawselect/pgdata` | **`8K`** | `/var/lib/postgresql/data` | PostgreSQL 17 数据文件与 `pgvector` 索引，严格对齐 8KB 数据页，消除随机写放大 | **开启**（核心资产，配合定时 `pg_dump` 至 `data/backup`） |
| `highspeed/rawselect/valkey` | **`16K`** | `/data` | Valkey 队列持久化小块状态（AOF/RDB） | 关闭 |
| `highspeed/rawselect/thumbs` | **`32K`** | `/cache/thumbs` | 瀑布流网格小缩略图（长边 `360px` WebP/JPEG，**15–30 KB/张**，单次 I/O 读完） | 关闭（纯派生缓存，可重建） |
| `highspeed/rawselect/previews` | **`128K`** | `/cache/previews` | ① 原色全尺寸预览（`1616×1080` JPEG，~350 KB）<br>② AI 评分用 sRGB 副本（~300 KB）<br>③ `768×768` 1:1 主体/人脸焦点高清切片（~120 KB） | 关闭（纯派生缓存，可重建） |
| `highspeed/rawselect/models` | **`1M`** | `/cache/models` | PyTorch / ONNX / HuggingFace 模型权重（**百 MB ~ 数 GB**，大块顺序读取，与图片缓存物理隔离） | 关闭（可自动校验重下） |

> **目录分片规则**：`/cache/thumbs` 与 `/cache/previews` 内一律采用 **2 级 SHA-256 前缀分目录**（如 `ab/cd/<sha256>.jpg`），避免单目录下堆积数万文件造成元数据检索退化。

**TrueNAS 初始化命令参考：**
```bash
zfs create -o compression=lz4 -o atime=off highspeed/rawselect
zfs create -o recordsize=8K   highspeed/rawselect/pgdata
zfs create -o recordsize=16K  -o com.sun:auto-snapshot=false highspeed/rawselect/valkey
zfs create -o recordsize=32K  -o com.sun:auto-snapshot=false highspeed/rawselect/thumbs
zfs create -o recordsize=128K -o com.sun:auto-snapshot=false highspeed/rawselect/previews
zfs create -o recordsize=1M   -o com.sun:auto-snapshot=false highspeed/rawselect/models
```

---

## 4. 仿 Immich 五容器微服务架构（Docker Compose）

将数据库、队列、Web/API、CPU 重度 I/O 解码、GPU 模型推理彻底解耦为 **5 个独立服务**：

```text
                       ┌──────────────────────────┐
  Browser (Win / Mac) ─►     rawselect-server     │ (FastAPI + Web UI, 无 GPU)
  Lightroom .lrplugin ─►  HTTP / SSE / Image API  │
                       └─────┬──────────────┬─────┘
                             │              │
                             ▼              ▼
                 ┌──────────────────┐  ┌──────────────────┐
                 │ rawselect-postgres│  │ rawselect-valkey │
                 │ pg17 + pgvector  │  │ 队列分发 + 进度流 │
                 └─────────▲────────┘  └────────┬─────────┘
                           │                    │
                           │    ┌───────────────▼──────────┐
    /mnt/data/Pictures/DSLR├───►│     rawselect-worker     │ (Ryzen 7 5800 16T, 无 GPU)
         (:ro 硬只读挂载)   │    │ 扫描 / ExifTool / 头读预览 │
                           │    │ LibRaw half_size / 1:1切图│
                           │    └───────────────┬──────────┘
                           │                    │ HTTP / 共享 /cache/previews
                           │                    ▼
                           │    ┌──────────────────────────┐
                           └────┤       rawselect-ml       │ (独占 RTX 3060 Ti 8GB CUDA)
                                │ 无状态推理服务 (nvJPEG +  │ (支持挂载 PC RTX 5080 远程节点)
                                │ DINOv2 / SigLIP2 / Blur) │
                                └──────────────────────────┘
```

### 各服务边界与安全隔离
1. **`rawselect-postgres` (`pgvector/pgvector:pg17`)**
   - 配置 `shared_buffers=256MB`、`effective_cache_size=1536MB`、`maintenance_work_mem=256MB`，容器 `mem_limit: 2g`（充分利用宿主 ZFS ARC，不重复占内存）。
   - 向量列统一采用 `halfvec`（fp16），节省 50% 内存与索引体积。
2. **`rawselect-valkey` (`valkey/valkey:8-alpine`)**
   - 轻量任务队列（如 ARQ / Redis Streams）与任务进度 Pub/Sub 实时推送，常驻内存 `< 30 MB`。
3. **`rawselect-server`（无 GPU）**
   - 承载 FastAPI REST 接口、SSE 进度推送、三级缓存图片流（内置 ICC Profile 注入与 HTTP `ETag` 强缓存）、Web 前端静态资源、手动触发「扫描/开始处理」接口、`.lrplugin` 待同步队列接口。
   - 唯一允许执行受控文件移动的服务：仅限将未受 LR 追踪的确认废片 `os.replace` 移入 `/media/dslr/_trash/<rel_dir>/`（代码层严禁调用 `unlink` / `rmtree`）。
   - **收益**：后台满载跑几千张 RAW 分析时，Web 审片台完全不抢 GIL/CPU/GPU，切图保持 `< 10 ms`；修改前端或 API 重启秒级完成，无需重载数 GB 模型。
4. **`rawselect-worker`（CPU 多进程池，无 GPU）**
   - 对 `/mnt/data/Pictures/DSLR` 采用 **`:ro` 硬只读挂载**（物理隔离 `data/Pictures/Immich`，且绝无误改原片可能）。
   - 内置 **ExifTool 常驻子进程池 (`-stay_open True`)**，直接从 RAW/DNG 原文件读取拍摄时间、GPS、快门、光圈、焦距、ISO、方向与色彩空间标签（完全不依赖读取 `.lrcat`）。
   - 负责头读预览提取、Adobe RGB → sRGB 转换、网格缩略图生成、`rawpy (LibRaw) half_size` 多进程解码与 `768×768` 1:1 主体/焦点切片生成，并向 `rawselect-ml` 发起批量推理调用。
5. **`rawselect-ml`（独占 RTX 3060 Ti 8GB CUDA）**
   - **不挂载原片盘、不直连数据库**，仅挂载 `/cache/models`（读写）与 `/cache/previews`（只读）。
   - 内置 **`GpuModelManager`**：限制单进程显存上限 `0.80`，启用 `expandable_segments:True`，**按 Stage 串行驻留单个模型并在阶段切换时主动释放显存**，确保 8 GB 显存绝不溢出到系统内存；所有 Transformer IQA 类输入强制限制长边 `<= 1024 px`。
   - **远程算力无缝扩展**：支持配置多个 ML 端点（如日常走本机 `http://rawselect-ml:8001`，遇急活可临时将任务指向 Windows 工作站 RTX 5080 上的同镜像容器）。

---

## 5. 核心数据模型与生命周期追踪规则

### 5.1 `ARW → Lightroom 无损压缩 DNG` 全生命周期无感追踪
用户日常工作流只导入 RAW，且会在 Lightroom Classic 中将原始 `.ARW` 转换为 **无损压缩 `.DNG`**（磁盘上可能只剩 `.DNG`，也可能 `.ARW` 与 `.DNG` 并存）。为确保转换前后**不丢历史分析、不丢人工标记、不降级预览画质**：

1. **逻辑照片主键与物理文件分离**
   - `photos` 表以 **`UNIQUE (rel_dir, stem)`**（相对目录 + 不带扩展名的主文件名，如 `("2025/2025-05-17", "_NJS0001")`）作为唯一逻辑照片标识。
   - `photo_files` 子表记录该逻辑照片名下的所有物理文件（`ext`、`rel_path`、`size_bytes`、`mtime_epoch`、`file_kind`: `raw_native` | `dng_lr_or_native` | `companion_non_raw`、`is_present`）。
2. **转换后重扫合并规则**
   - 当 `_NJS0001.ARW` 被转为 `_NJS0001.DNG`（即使原 `.ARW` 已被删除），增量扫描按 `(rel_dir, stem)` 自动匹配到原有 `photo_id`：更新 `photo_files` 在位状态，**100% 保留原有的评分、向量、焦点切片和人工标记**。
3. **高画质缓存防降级保护**
   - Lightroom 生成的 DNG 内嵌预览通常仅 `1024×683` 且存在明显评分偏置，而原始 ARW 内嵌预览为 `1616×1080`。
   - 规则：只要 `photos` 记录已有源自原生 RAW（`preview_source_kind = 'raw_native'`）的缓存预览与 AI 结果，后续出现同名 `.DNG` 时**严禁覆盖降级或重跑**；若某张照片首次入库时就只有 `.DNG`（无原生 `.ARW`），则由 `worker` 在 `half_size` 解码阶段顺手生成一张干净的 `1616px` 高清预览写入缓存。
4. **冗余文件与伴生非 RAW 提示**
   - **伴生非 RAW（`companion_non_raw`）**：当同一 `(rel_dir, stem)` 下已存在有效 RAW/DNG 原片，且同时存在同名 `.JPG` / `.HIF` 时，将其标记为待清理伴生文件并提示用户一键清理。
   - **ARW + DNG 双文件并存提示**：当同名 `.ARW` 与 `.DNG` 同时存在时，像素读取优先走 `.ARW`，并在管理页汇总提示“已存在 DNG、旁边的原始 ARW 可按需清理”；而向 Lightroom `.lrplugin` 推送同步路径时，优先返回在位的 `.DNG` 路径。

### 5.2 手动触发与双作业模式分流（无 `inotify`）
- **不做文件系统实时监听**：避免万兆拷片中途读到未写完的半截 RAW 文件，或把同一组连拍切碎。
- **显式手动触发与两类作业模式**：等一批文件传完后，用户在 Web 界面手动发起任务，按目的分流以省去无谓的半解开销：
  1. **`ingest_only`（快速归档索引模式，面向存量已筛成片库）**：仅执行目录扫描、`extract_thumb()` 秒级提取预览、生成显示缓存及 `SigLIP 2 / DINOv2` 向量，**跳过 `LibRaw half_size` 解码**；
  2. **`cull`（完整废片初筛模式，面向新拍待筛目录）**：采用 **1 个顺序预读线程（按文件名顺序读取 RAW 字节流进内存队列，吃满机械盘顺序带宽）+ 多进程 CPU 解码池** 并行执行 `LibRaw half_size`、人脸检测、`768×768` 1:1 诊断切图及全套模糊/失焦模型评分，经 SSE 实时推送进度。

### 5.2b 普适三轨像素来源隔离规范（经 DQT / `bpp` 真片探针修正定版）
1. **预览精准定位**：主路径采用 LibRaw `extract_thumb()`（按 TIFF IFD 偏移 `seek` 读取，2–8 ms 命中全尺寸或标准预览，不受文件首尾位置或嵌套 EXIF EOI 影响），字节头扫描仅作无传感器测试桩回退。
2. **三轨像素严格解耦**（不在任何路径上使用与清晰度强混淆的 `bpp` 门禁或滞后的 XMP 门禁）：
   - **显示轨（Display）**：内嵌图长边 `≥ 1400 px` 直接采用（若 `> 2048 px` 则限缩至 `2048 px` 控制缓存体积）；不足 `1400 px` 时由半解图渲染补建 `2048 px` 浏览图；
   - **语义与曝光轨（Model & Exposure）**：只要内嵌图长边 `≥ 640 px`，一律将转换后的 sRGB 内嵌图喂给 `DINOv2 / SigLIP 2`（防止同组混入暗 17–20 灰阶的半解渲染图拆散连拍）；曝光异常检测**只读内嵌图**并记录色调家族（`camera_arw` / `lr_dng` / `camera_other`），仅在同一色调家族、同一场景内做相对比较；
   - **对焦与模糊诊断轨（Diagnostic，仅 `cull` 模式执行）**：统一采用 `LibRaw half_size`（`no_auto_bright=False`）。解码后强制核验输出尺寸与 `raw.sizes` 比例，遇到无 CFA 的**线性 DNG**（`half_size` 被静默忽略返回全尺寸）时显式 `0.5×` 缩半并独立标记来源，确保 `768×768` 切片的物理像素尺度恒定；裁剪中心直接在半解诊断图上检测。
3. **同组同源与损坏熔断**：同一比较组内诊断来源必须一致；`LibRaw` 解码失败细分为 **`corrupt_raw`（文件损坏不可读，显式告警）** 与 **`unsupported_raw`（特殊新型格式不支持，跳过对焦判删、严禁拿小缩略图误判成废片）**。

### 5.3 PostgreSQL 17 + `pgvector` 核心表结构概览
- `schema_migrations (version PK, applied_at)`：版本化 SQL 迁移记录。
- `photos`：`id BIGSERIAL PK`、`shoot`、`rel_dir`、`stem`（`UNIQUE(rel_dir, stem)`）、`capture_time`、`capture_epoch`、`orient`、`preview_cs`（`adobe_rgb` | `srgb`）、`preview_source_kind`、`thumb_key`、`preview_orig_key`、`preview_srgb_key`、`focus_crop_key`、`focus_crop_box JSONB`、`status`、`created_at`、`updated_at`。
- `photo_files`：`id BIGSERIAL PK`、`photo_id FK`、`ext`、`rel_path UNIQUE`、`file_kind`、`size_bytes`、`mtime_epoch`、`is_present BOOLEAN`。
- `exif_meta`：`photo_id PK FK`、`camera_make`、`camera_model`、`lens_model`、`focal_length_mm`、`focal_35mm`、`shutter_s DOUBLE PRECISION`（支持安全快门计算）、`f_number`、`iso`、`exposure_bias`、`gps_lat DOUBLE PRECISION`、`gps_lon DOUBLE PRECISION`、`gps_alt`、`raw_width INT`、`raw_height INT`、`raw_tags JSONB`。
- `stage_states`：`photo_id FK`、`stage TEXT`、`version INT`、`backend TEXT`、`status TEXT`（`ok` | `failed` | `skipped`）、`duration_ms INT`、`error TEXT`、`updated_at`（`PRIMARY KEY (photo_id, stage)`，实现幂等增量与失败跳过，`--retry-failed` 可重跑）。
- `embeddings`：`photo_id FK`、`model TEXT`、`version TEXT`、`backend TEXT`（显式区分 `cuda_nvjpeg` vs `cpu_cv2`，严禁混用）、`dim INT`、`vec halfvec NOT NULL`（`PRIMARY KEY (photo_id, model)`，按模型建 `halfvec_cosine_ops` 局部 HNSW 索引）。
- `faces`：`id BIGSERIAL PK`、`photo_id FK`、`face_idx SMALLINT`、`bbox_norm REAL[4]`、`det_score REAL`、`width_ratio REAL`（人脸宽占画面短边比例，解绑 A7R3 硬编码像素值）、`eye_sharpness_max REAL`、`eye_sharpness_min REAL`、`face_sharpness REAL`、`blink_score REAL`、`ear_min REAL`、`gaze_offcenter REAL`、`head_yaw REAL`、`head_pitch REAL`、`thumb_gray BYTEA`（用于同人脸跨帧 look-alike 匹配）、`face_emb halfvec(512)`（预留给 M4 InsightFace）。
- `quality_metrics`：`photo_id PK FK`、全套强类型数值列（预览曝光均值/高光死白/暗部死黑、半解全局/网格/主体掩码高频清晰度、方向性运动模糊指标、模型模糊失真分、综合技术画质分等，高频筛选列均建索引）。
- `cull_results`：`photo_id PK FK`、`scene_id TEXT`、`scene_category TEXT`（`portrait` | `documentary` | `landscape`、`category_manual BOOLEAN`）、`group_id TEXT`、`tier TEXT`（`keep` | `reject_hard` | `reject_dup` | `review_suspect`）、`deletable BOOLEAN`、`stars SMALLINT`、`quality_pct REAL`、`reasons TEXT[]`（如 `misfocus_subject`、`motion_blur`、`eyes_closed`、`exposure_off`、`worse_in_group`）、`updated_at`。
- `marks`：`photo_id PK FK`、`user_pick SMALLINT`（`1` 留 / `-1` 删 / `0` 未标）、`user_stars SMALLINT`、`accepted_suggestion BOOLEAN DEFAULT FALSE`、`updated_at`。
- `lr_sync_queue`：`id BIGSERIAL PK`、`photo_id FK`、`target_rel_path TEXT`、`action TEXT`（`reject_flag`）、`synced_at TIMESTAMPTZ`。
- `jobs`：`id UUID PK`、`job_type TEXT`、`target_dir TEXT`、`status TEXT`、`stage_current TEXT`、`done_count INT`、`total_count INT`、`error TEXT`、`created_at`、`started_at`、`finished_at`。

---

## 6. 色彩管理、1:1 极速焦点对比与双轨安全删片

### 6.1 基础色彩管理双轨管线
- 提取预览时通过 ExifTool / TIFF 头判定内嵌预览色彩空间（如 Sony Adobe RGB `InteropIndex=R03` vs sRGB）。
- **AI 侧**：所有视觉模型统一读取预先转换好的 **sRGB 预览副本**，消除广色域预览直接当 sRGB 解读造成的偏色与评分漂移。
- **显示侧**：`rawselect-server` 向浏览器返回原色预览字节时，动态注入标准 sRGB 或精确构造的 **Adobe RGB (1998) ICC Profile**，Windows / macOS 现代浏览器自动映射至显示器色域，满足初筛色彩还原需求。

### 6.2 `highspeed` 预切图支撑 `< 5 ms` 的 1:1 对焦对比
- 原片位于机械硬盘池（`data`），若审片时临时读取 4 张 82 MB RAW 解码对比会有数秒延迟。
- 在 `rawselect-worker` 执行 `half_size` 分析阶段时，内存中已有解码好的半尺寸图像，直接围绕 **主检测人脸（眼部中心）或显著主体最高频焦点区** 裁出一张 `768×768`（JPEG Q92，~120 KB）的 1:1 切片存入 `highspeed/rawselect/previews`（5 万张仅占 ~6 GB）。
- 审片台进入连拍对比或废片复核时，直接从 NVMe 固态池秒读 1:1 切片（`< 5 ms`）；仅当用户手动拖拽查看画面边缘任意坐标时，才按需回源解码并缓存于进程 LRU 中。

### 6.3 双轨安全删片（彻底规避 Lightroom `!` 缺失文件警告）
1. **已受 Lightroom 追踪的目录（当前全量历史库及已导入目录）**
   - 严禁在 Lightroom 背后直接删除或移走已入库文件，也严禁直接改写 `.lrcat`。
   - 用户在 Web 审片台确认废片后点击 **「加入待同步 Lightroom 删除队列」**；
   - 在 Lightroom Classic 中点击轻量官方插件 **`RawSelectBridge.lrplugin`**（~150 行 Lua，通过 `LrHttp` 拉取待办列表），1 秒内将对应照片（`.DNG` 或 `.ARW` 均支持，不写 XMP、绝不覆盖已有修图参数）批量标记为 **拒绝黑旗 `X` (`pickStatus = -1`)** 并汇总进 `AI_Rejects` 收藏夹；
   - 用户在 Lightroom 内按 `Ctrl + Backspace`（macOS `Cmd + Delete`）确认「从磁盘删除」，由 Lightroom 官方同步清理目录记录与磁盘文件。
2. **尚未导入 Lightroom 的新拍目录（以及未入库的伴生非 RAW / 冗余旧 ARW）**
   - 新拍拷入 NAS 后先在 Web 审片台完成初筛，确认删除的废片一键软删除（`rename` 移入 `/mnt/data/Pictures/DSLR/_trash/<rel_dir>/`，瞬间完成且支持一键撤回），初筛干净后再导入 Lightroom。

---

## 7. 目标仓库目录结构（Monorepo）

> 在新引擎未完成 M0–M2 验收切换前，根目录原有 `tools/` 与根 venv 保持不动，互不干扰。

```text
DSLR-RAW-select/
├─ AGENTS.md  README.md  HANDOVER.md
├─ docs/
│  ├─ architecture.md              # 本总体规划与架构定稿文档
│  └─ benchmarks.md                # M1 真片全面重测数据与模型选型报告
├─ deploy/
│  └─ truenas/
│     ├─ docker-compose.yml        # postgres + valkey + server + worker + ml 五容器编排
│     ├─ .env.example              # 端口、数据库密码、路径挂载模板
│     └─ README.md                 # TrueNAS ZFS Dataset 创建与部署运维手册
├─ backend/                        # Python 3.12 后端工作区 (uv 管理，cu128 源)
│  ├─ pyproject.toml  uv.lock
│  ├─ Dockerfile.cpu               # server & worker 镜像 (Python 3.12 + ExifTool + LibRaw)
│  ├─ Dockerfile.ml                # ml 镜像 (CUDA 12.8 + PyTorch + nvJPEG + ONNX Runtime)
│  ├─ src/rawselect/
│  │  ├─ common/                   # 配置、UTF-8 日志、时间/哈希工具、ICC 构造与色彩转换
│  │  ├─ db/                       # psycopg3 连接池、SQL 版本化迁移 (0001_init.sql...)、Repository
│  │  ├─ queue/                    # Valkey 任务投递、消费与 SSE 进度广播
│  │  ├─ ingest/                   # 手动目录扫描、(rel_dir, stem) ARW/DNG 合并、ExifTool 常驻池、头读预览
│  │  ├─ imaging/                  # 方向统一旋转、三级缓存生成、LibRaw 半解池、1:1 焦点切图
│  │  ├─ pipeline/                 # Stage 抽象基类、幂等状态管理、调度器
│  │  ├─ stages/                   # 可插拔业务阶段 (embed_dinov2, category_siglip2, blur_focus, faces, cull...)
│  │  ├─ ml_service/               # rawselect-ml FastAPI 推理服务 + GpuModelManager
│  │  ├─ server/                   # rawselect-server FastAPI 主服务 (照片/图片流/任务/删片/LR 桥接)
│  │  └─ cli.py                    # 管理与诊断 CLI (doctor, db migrate, scan, bench...)
│  └─ tests/                       # 单元与集成测试 (追踪合并规则、色彩/ICC、预览提取、API 等)
├─ web/                            # 高性能现代 Web 审片台前端 (虚拟滚动瀑布流 + 1:1 并排对比 + 快捷键)
├─ lrplugin/
│  └─ RawSelectBridge.lrplugin/    # Lightroom Classic 官方 Lua 桥接插件 (Info.lua, SyncRejects.lua)
└─ benchmarks/                     # M1 第一性原理重测脚本 (预览/DNG 特性重测、跑焦/运动模糊模型横评)
```

---

## 8. 分阶段实施路线与验收标准（M0 → M4）

### M0：稳固通用引擎底座（Engine Base）与五容器贯通
- **内容**：
  1. 搭建 `backend/`（`uv` + `cu128` 锁版本）与 `deploy/truenas/docker-compose.yml` 五服务配置；
  2. 完成 PostgreSQL + `pgvector` 初始化迁移脚本与连接池；
  3. 实现 `(rel_dir, stem)` 扫描器（完整覆盖 `ARW`、`DNG`、`ARW+DNG` 转换合并、高画质缓存防降级、伴生非 RAW 检测）+ ExifTool 常驻池直读 EXIF/GPS；
  4. 实现头读预览、Adobe RGB/sRGB 转换与 ICC 注入、`highspeed` 三级缓存落盘；
  5. 打通 `server`（手动触发按钮 API + SSE 进度 + 图片流接口）↔ `valkey` ↔ `worker` ↔ `ml`（`GpuModelManager` + 健康自检）全链路，配套完整单元测试。
- **验收**：TrueNAS（或本地联调）5 容器健康拉起；手动点选一个测试拍摄目录，自动完成入库、EXIF/GPS 解析、三级预览缓存生成，模拟 `ARW → DNG` 转换后重扫 `photo_id` 与缓存零丢失，单测全绿。

### M1：第一性原理全面重测与糊片模型选型（Benchmark Gate）
- **内容**（不盲信历史结论，用真片数据重新说话）：
  1. 从多机身 RAW 及 Lightroom 无损压缩 DNG 中构建标准真片评测集（覆盖四类关键样本：**① 主体跑焦但背景/衣物锐、② 快门过慢导致手抖/动态糊、③ 大光圈浅景深虚化但主体锐利的好片、④ 暗光高感噪点但合焦准的好片**）；
  2. 重新实测各格式预览提取、LR DNG 半解补建高清预览、方向与色域一致性；
  3. 横向实测候选废片特征与模型组合：
     - **主体区域提取**：YuNet 人脸/眼部 ROI + 轻量显著主体分割掩码（BiRefNet-lite / YOLO-seg 等）映射回 `LibRaw half_size` 计算局部高频清晰度（根治背景锐骗过全局网格）；
     - **运动模糊与散焦专项特征/模型**：2D 频谱方向性高频衰减（各向异性模糊）+ EXIF 快门/焦距安全快门比值 + 现代失真感知模型（如 ARNIQA、LIQE、TOPIQ-NR 等模糊维度评分）；
     - **场景分类模型**：实测 **SigLIP 2** 零样本分类（含双人/婚礼/跟拍/活动/风光/静物）对比旧 CLIP。
- **验收**：产出 `docs/benchmarks.md` 实测准确率/召回率报告，在**对历史已精修导出好片零误杀**的前提下，选出检出跑焦与运动模糊最优、且在 RTX 3060 Ti 8GB 上吞吐达标的模型组合。

### M2：首个业务模块上线 —— 废片识别、连拍分组与双轨清理后端
- **内容**：
  1. 将 M1 胜出的主体失焦检测、快门运动模糊检测、SigLIP 2 场景路由、DINOv2 连拍分组、同人脸跨帧锐度对比、原始预览曝光偏差、眨眼检测封装为标准 `Stage` 接入 `worker` + `ml`；
  2. 在半解阶段同步裁出 `768×768` 1:1 主体/眼部切片存入 `/cache/previews`；
  3. 产出清晰的分级结论：`reject_hard`（明确跑焦/手抖糊/闭眼/严重曝光失误）、`reject_dup`（连拍组内明显次优）、`review_suspect`（边缘疑似问题待一眼复核）、以及伴生非 RAW / 冗余双文件清理提示；
  4. 完成 `_trash` 软删除与撤回接口、以及 `lr_sync_queue` 待同步黑旗接口。
- **验收**：对完整实拍目录运行流水线，废片理由准确可解释，1:1 切片读取 `< 5 ms`，`_trash` 移入与恢复安全无误。

### M3：高性能 Web 审片台 + Lightroom `.lrplugin` 桥接闭环
- **内容**：
  1. 开发现代轻量 Web 审片台：5 万图 60fps 虚拟滚动网格、原色 ICC 预览显示、按拍摄/场景/废片类型筛选、手动触发扫描处理面板与实时进度条；
  2. 打造 **极速废片复核工作台**：同组/疑似废片并排展示，一键同步瞬开 1:1 焦点/眼部切片、WebGL 焦点峰值叠加、单手全键盘流（`P` 留 / `X` 删 / `A` 采纳建议 / `1-5` 星 / `Z` 1:1 / `C` 对比最佳）；
  3. 编写并验证 `RawSelectBridge.lrplugin`：在 Lightroom Classic 内一键拉取确认废片并标为 Reject 黑旗 `X`，配合 `Ctrl+Backspace` 完成无感物理清理；
  4. 新系统稳定接管日常初筛后，清理根目录遗留旧 `tools/` 与根 venv。
- **验收**：5 万张规模滚动流畅无卡顿，Windows 初筛体验闭环，Lightroom 侧删片零 `!` 缺失警告。

### M4：Excire 智能检索增值模块（按需迭代挂载）
- **内容**：复用 `Stage` 框架与 `pgvector` 底座，依次挂载：
  1. **SigLIP 2 中英自然语言语义搜索** + 结构化条件混合过滤（时间、相机、镜头、快门、星级 + 语义描述）；
  2. **InsightFace (ArcFace)** 人脸特征提取、自动聚类与人物命名检索；
  3. **离线 GeoNames（中英行政区划）** 逆地理编码（直接基于 ExifTool 读取的原片 GPS）与地点/半径检索。
