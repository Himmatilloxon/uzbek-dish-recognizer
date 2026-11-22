# Using external image datasets in free Kaggle / Colab notebooks without a local download (late 2026)

Research date: 2026-11-22. Kaggle's own docs pages (kaggle.com/docs/*) render with JavaScript and could not be fetched directly. Kaggle numbers below come from search snippets of those docs, from Kaggle forum/product posts, and from third-party 2026 guides that quote the docs. Each claim carries a source. Check the live pages before relying on exact numbers.

## 1. Kaggle notebook limits (GPU, quota, session, disk, RAM, CPU, internet, inputs)

### Takeaway
A free Kaggle notebook gives about 30 GPU hours a week, at most 12 hours per session, 4 CPU cores, about 29 GB RAM, and 20 GB of persistent output in /kaggle/working. Since 15 September 2026 the only GPU is reportedly "T4 x2"; the P100 has been retired. GPU and internet need a phone-verified account. That is enough for frozen-CLIP feature extraction and fine-tuning on 15-50k images.

### Cited Findings
- GPU quota is "30 hours or sometimes higher, depending on demand and resources", and it resets weekly. This is quoted from Kaggle's GPU tips page. — [Fastero: Kaggle Notebooks Free GPU (2026)](https://fastero.com/blog/kaggle-notebooks); [gabrubuilds: Free Kaggle GPU (2026)](https://gabrubuilds.com/guides/kaggle-free-gpu/)
- GPU hardware is "GPU T4 x2" (two separate NVIDIA T4 cards, 16 GB each). One guide says "Kaggle retired the P100 on 15 September 2026" and that T4 x2 is the only GPU option. — [gabrubuilds](https://gabrubuilds.com/guides/kaggle-free-gpu/). Fastero repeats the retirement but notes Kaggle's docs table still listed the P100 when it checked on 31 Oct / 11 Nov 2026, and that a P100 request now runs on T4 x2. — [Fastero](https://fastero.com/blog/kaggle-notebooks). **Conflict / may have changed.**
- TPU: v5e-8 (replaced the v3-8), up to 20 hours a week, 9 hours per session. — [Fastero](https://fastero.com/blog/kaggle-notebooks); [aifree.dev](https://aifree.dev/offer/kaggle-free-gpu-tpu)
- Per the Kaggle docs table: 4 CPU cores for CPU and GPU sessions, 30 GB RAM on CPU sessions, 29 GB RAM on GPU sessions, and 12-hour sessions for CPU/GPU (9 hours for TPU). — [Fastero](https://fastero.com/blog/kaggle-notebooks)
- Idle timeout: the Kaggle notebook docs say 20 minutes for interactive sessions, while the GPU tips page mentions a "60 minute idle timeout". The sources conflict, so plan for 20 minutes. — [Fastero](https://fastero.com/blog/kaggle-notebooks); [gabrubuilds](https://gabrubuilds.com/guides/kaggle-free-gpu/)
- Persistent output: "up to 20 GBs of output from a Notebook may be saved to disk in /kaggle/working". Older forum posts cite 5 GB, which is outdated. — [search summary of kaggle.com/docs/notebooks and Kaggle boilerplate](https://www.kaggle.com/docs/notebooks); [Kaggle forum: disk space](https://www.kaggle.com/general/177616)
- A product-feedback bug report says notebook outputs are limited to 500 items (files). — [Kaggle product feedback 420538](https://www.kaggle.com/product-feedback/420538). This means a pipeline should write shards or zip/tar files, not thousands of loose JPEGs, to /kaggle/working.
- Scratch: everything outside /kaggle/working (including /kaggle/temp) is erased when the session ends. The guides give no size for /kaggle/temp. — [Fastero](https://fastero.com/blog/kaggle-notebooks); [gabrubuilds](https://gabrubuilds.com/guides/kaggle-free-gpu/)
- GPU quota is consumed for as long as a GPU session is open, not only while code runs. — [Fastero](https://fastero.com/blog/kaggle-notebooks)
- "Save & Run All" (commit) runs as its own session that continues after the browser tab closes, and the output is saved with the notebook version. Notebooks can be scheduled daily, weekly or monthly, or to run when an input dataset updates (at most once a day). — [Fastero](https://fastero.com/blog/kaggle-notebooks)
- Phone verification is required before the GPU and internet toggles work. — [gabrubuilds](https://gabrubuilds.com/guides/kaggle-free-gpu/); [Fastero (citing course guides)](https://fastero.com/blog/kaggle-notebooks)
- One account per person; duplicate accounts risk a ban. — [gabrubuilds](https://gabrubuilds.com/guides/kaggle-free-gpu/)
- Colab Pro users can link accounts for 15 (Pro) or 30 (Pro+) extra Kaggle GPU hours a week, described as a limited-time experiment. — [Fastero](https://fastero.com/blog/kaggle-notebooks)
- Reading a secret in a notebook (Add-ons > Secrets): `from kaggle_secrets import UserSecretsClient; UserSecretsClient().get_secret("HF_TOKEN")`. — [Kaggle notebook docs pattern, as relayed while fetching kaggle.com/docs/notebooks](https://www.kaggle.com/docs/notebooks). The Kaggle CLI README also points to Kaggle Secrets for credentials inside notebooks. — [Kaggle API README](https://github.com/Kaggle/kaggle-api/blob/main/docs/README.md)

### Inferences
- T4 x2 gives 2x16 GB, but a CLIP ViT-B/16 or ViT-L/14 fine-tune on 15-50k images fits on one T4. Use the second GPU only through DDP or by running feature extraction in parallel.
- With 4 CPU cores, JPEG decoding and augmentation will likely bottleneck the GPU. Pre-resize images to about 256-336 px once (as webdataset shards or a cached feature file) and save them as a Kaggle dataset, so later sessions only decode small images.
- Use "Save & Run All" for long training. The run survives a closed browser, and the outputs (checkpoints, logs) become a versioned artefact.

### Gaps
- Exact /kaggle/temp size, and the maximum number of datasets/models attached as inputs per notebook. I found no reliable 2026 source; older community figures are 20 GB+ scratch and 20+ inputs, unverified. Check on the live machine: `!df -h /kaggle/working /kaggle/temp /kaggle/input; nproc; free -h; nvidia-smi`.
- I could not fetch an official Kaggle announcement of the P100 retirement date; only third-party guides report it.

## 2. Kaggle datasets: attaching inputs, private storage, creating datasets with no laptop transfer

### Takeaway
Attach any public or own-private Kaggle dataset, model, or other notebook's output with "Add Input". It appears read-only under /kaggle/input/<slug>/ and nothing is downloaded locally. Private datasets stay private by default, with up to 200 GB per dataset and 200 GB total private quota. To create a dataset without the laptop, write files to /kaggle/working and either (a) make the notebook version's output a dataset, or (b) run `kaggle datasets create` from inside the notebook.

### Cited Findings
- Kaggle docs (snippet): "200GB per dataset limit" and "200GB max private datasets quota". Datasets are capped at 50 top-level files; Kaggle suggests an archive or subfolders if you have more. — [Kaggle docs: datasets (search snippet)](https://www.kaggle.com/docs/datasets)
- Kaggle doubled the private quota and raised the public dataset max size from 100 GB to 200 GB. — [Kaggle product feedback: "Doubling of Private Quota and Public File Size Limit"](https://www.kaggle.com/discussions/product-feedback/512322). Older figures (20 GB, 100 GB) appear in books and posts and are outdated. — [Packt: Kaggle Book](https://packtpub.com/en-in/product/the-kaggle-book-9781801817479/chapter/organizing-data-with-datasets-3/section/setting-up-a-dataset-ch03lvl1sec07)
- One book notes the quota counts uncompressed size, so zipping does not save quota. — [Packt, Developing Kaggle Notebooks (search summary)](https://subscription.packtpub.com/book/data/9781835083208/3/ch03lvl1sec16/gathering-the-data). Unverified against current docs.
- CLI: `kaggle datasets init -p <folder>` creates `dataset-metadata.json` (title, id `username/slug`, licenses). `kaggle datasets create -p <folder>` uploads it, and datasets are **private by default** (`-u/--public` makes one public). `-r/--dir-mode` controls subfolders: `skip` (default, ignores them), `zip`, or `tar`. `-t` keeps tabular files as-is (by default they are converted to CSV). `kaggle datasets version -p <folder> -m "msg"` adds a version, and `-d` deletes old versions. `kaggle datasets download -p <dir> --unzip` downloads. — [Kaggle API docs: datasets.md](https://github.com/Kaggle/kaggle-api/blob/main/docs/datasets.md)
- **Pitfall:** the default `--dir-mode skip` silently drops subfolders such as `train/plov/*.jpg`. Pass `-r zip` or `-r tar`, or upload a single tar/zip/parquet file. — [Kaggle API docs: datasets.md](https://github.com/Kaggle/kaggle-api/blob/main/docs/datasets.md)
- CLI authentication (current): `kaggle auth login` (OAuth), the `KAGGLE_API_TOKEN` env var (a token from the settings page), `~/.kaggle/access_token`, or the legacy `kaggle.json` from "Create Legacy API Key". The CLI requires Python 3.11+. — [Kaggle API README](https://github.com/Kaggle/kaggle-api/blob/main/docs/README.md). **This changed in 2025-26**: older tutorials only show `kaggle.json` or `KAGGLE_USERNAME`/`KAGGLE_KEY`.
- A dataset can be provisioned from a Kaggle notebook's output; the output becomes the dataset's content. — [vsoch: kaggle datasets](https://vsoch.github.io/2018/kaggle-datasets) (old), [Packt: Kaggle datasets](https://www.packtpub.com/en-ee/product/developing-kaggle-notebooks-1-9781805128519/chapter/introducing-kaggle-and-its-basic-functions/kaggle-datasets)
- The "New Dataset" dialog can take a GitHub repository URL; Kaggle lists the files it will import. — [Data Versioning gitbook (undated)](https://stephanosterburg.gitbook.io/scrapbook/data-science/kaggle-1/data-versioning). A Kaggle forum answer treats a GitHub repo added as a dataset like any external data under /kaggle/input. — [Kaggle forum 141256](https://kaggle.com/getting-started/141256)
- I found no native, documented Kaggle feature that re-pulls a remote URL on a schedule. The community pattern is a scheduled job (GitHub Actions, or a scheduled Kaggle notebook) that calls `kaggle datasets version`. — [Plain English: auto-updating dataset with Kaggle API + GitHub Actions](https://python.plainenglish.io/how-to-build-an-auto-updating-open-source-dataset-using-kaggle-api-and-github-actions-a7b010eca222)

### Inferences
- **No-laptop recipe A (output to dataset):** a "builder" notebook with internet ON downloads the source (HF, URL list, img2dataset) into /kaggle/working/shards/*.tar and is committed with "Save & Run All". Then either attach that notebook's output directly as an input to the training notebook (Add Input > Notebook Output), or click "New Dataset" from the output so it gets its own versioned slug. Mind the 20 GB and roughly 500-file output limits.
- **No-laptop recipe B (CLI inside the notebook):** store a Kaggle API token as a Kaggle Secret, then run `os.environ["KAGGLE_API_TOKEN"] = UserSecretsClient().get_secret("KAGGLE_API_TOKEN")` and `!kaggle datasets create -p /kaggle/temp/mydata -r tar`. Uploading from /kaggle/temp avoids the 20 GB working limit, but the 200 GB private quota still applies.
- The "New Dataset > Link/URL" and "GitHub" options in the web UI are a third no-laptop path for single files at public URLs (for example a public zip). Re-verify that the URL option still exists in the 2026 UI.

### Gaps
- Official current text of Kaggle's dataset docs (the URL/GitHub/GCS import options, per-file size limits, max attached inputs). The pages are JavaScript-only and could not be fetched.
- Whether notebook-output-as-input counts toward the private dataset quota.

## 3. Hugging Face datasets inside Kaggle (streaming, hf_hub_download, pushing private repos)

### Takeaway
Datasets on the Hub (such as the Central Asian Food Dataset parquet) can be streamed or downloaded straight into the Kaggle VM's disk with `datasets` / `huggingface_hub`, using an HF token from Kaggle Secrets. Processed shards or checkpoints can be pushed to a **private** HF repo; free accounts get 100 GB private storage.

### Cited Findings
- `load_dataset(repo, split="train", streaming=True)` returns an `IterableDataset` without downloading the files. For parquet, `columns=[...]` and `filters=[(...)]` stream only the needed columns and rows. — [HF datasets docs: Stream](https://huggingface.co/docs/datasets/stream)
- Streaming is slower than downloading once and calling `.to_iterable_dataset(num_shards=64)` on local files. The docs label the local route "faster" and `streaming=True` "slower". — [HF datasets docs: Stream](https://huggingface.co/docs/datasets/stream)
- Shuffle with `.shuffle(seed, buffer_size=10_000)` (default buffer 1,000). `set_epoch()` reshuffles each epoch. `reshard()` helps when a parquet dataset has few files. `take()`/`skip()` lock the shard order, so shuffle first. — [HF datasets docs: Stream](https://huggingface.co/docs/datasets/stream)
- A PyTorch `DataLoader(iterable_dataset, num_workers=4)` splits shards across workers. `state_dict()`/`load_state_dict()` and torchdata's `StatefulDataLoader` let you resume mid-epoch. — [HF datasets docs: Stream](https://huggingface.co/docs/datasets/stream)
- `IterableDataset.push_to_hub("user/name", num_proc=8)` uploads progressively as parquet; `num_shards` controls the file count. — [HF datasets docs: Stream](https://huggingface.co/docs/datasets/stream)
- HF free user/org: 100 GB private storage and "best-effort" public storage. Recommendations: fewer than 100k files per repo, fewer than 10k entries per folder (a hard limit), files under 200 GB (hard limit 500 GB per file), and `upload_folder`/`hf upload` auto-split large commits. Parquet and WebDataset are the recommended formats for image datasets. — [HF Hub docs: Storage limits](https://huggingface.co/docs/hub/en/storage-limits)

### Inferences
- For a 1 GB dataset, use `snapshot_download(repo_id, repo_type="dataset", local_dir="/kaggle/temp/cafd")` (or `load_dataset` without streaming) once per session. It is faster and simpler than streaming, and lets you shuffle and run multiple epochs. Streaming pays off only for corpora far larger than the VM disk, such as LAION/DataComp metadata.
- Put the HF token in Kaggle Secrets (`HF_TOKEN`) and call `huggingface_hub.login(token=...)`. Never hard-code it in a notebook, because notebook versions can be made public.
- The private Telegram data could live either as a private Kaggle dataset or as a private HF dataset repo (100 GB free). Kaggle keeps it closer to the GPU and needs no token.

### Gaps
- I found no measured Kaggle-to-HF download throughput. Anecdotally it is fast (both sit on cloud backbones), but I have no cited number. Measure it with `time snapshot_download(...)`.

## 4. img2dataset inside Kaggle/Colab (URL lists, LAION/DataComp metadata, Wikimedia/Openverse)

### Takeaway
img2dataset reads txt/csv/parquet URL lists (with `url_col`/`caption_col`) and writes resized webdataset tar shards, which suits Kaggle's output limits. Its published speeds (about 1,300 img/s) come from beefy machines with good DNS. On a 4-core Kaggle VM expect a fraction of that, still enough for tens of thousands of images within one session.

### Cited Findings
- Input formats: txt, csv/tsv, json/jsonl (optionally gzipped), and parquet; `url_col` defaults to `url`, and `caption_col` defaults to none. — [img2dataset README](https://github.com/rom1504/img2dataset)
- Output formats: `files` (fine up to about 1M), `webdataset` (recommended, tar shards), `parquet`, `tfrecord`, and `dummy`. — [img2dataset README](https://github.com/rom1504/img2dataset)
- Key flags: `processes_count` (set to the core count), `thread_count` (default 256), `image_size` (default 256), `resize_mode` (border/keep_ratio/center_crop/no), `encode_quality` (95), `number_sample_per_shard` (10,000), `min_image_size`, `max_aspect_ratio`, `disable_all_reencoding`, and `incremental_mode`. — [img2dataset README](https://github.com/rom1504/img2dataset)
- Disk at 256x256: about 29.9 GB per 1M images as JPG q95, or about 23.8 GB as WebP q95. — [img2dataset README](https://github.com/rom1504/img2dataset)
- Throughput: about 1,350 img/s on one machine (18M images in 3.7 h), needing about 130 MB/s bandwidth; resizing can use up to 16 cores. The README recommends a local DNS resolver (bind9 or knot) for speed. — [img2dataset README](https://github.com/rom1504/img2dataset)
- By default it skips images whose X-Robots-Tag is noai/noindex/noimageai/noimageindex; `--disallowed_header_directives '[]'` overrides this. — [img2dataset README](https://github.com/rom1504/img2dataset)
- The Colab FAQ bans file hosting/media serving unrelated to interactive compute, torrenting, proxies, mining, and multiple accounts. Free runtimes without compute units also disallow SSH/remote desktops and distributed-computing workers. — [Colab FAQ](https://research.google.com/colaboratory/faq.html)

### Inferences
- Rough Kaggle estimate (not measured): 4 cores with about 64-128 threads per process and resizing to 256 might give roughly 100-300 img/s. Then 50k URLs take about 3-10 minutes, plus failures (typically 20-40% dead links in old web metadata). One session is plenty. 50k images at 256 px JPG q95 is about 1.5 GB, well inside 20 GB.
- Pipeline: (1) stream a caption-indexed metadata parquet with `load_dataset(..., streaming=True, columns=["url","caption"])` and filter it with regexes or CLIP-text similarity for dish names (plov/osh, lagman, manti, samsa, shashlik, chuchvara, norin, beshbarmak, non). (2) Write the filtered `urls.parquet`. (3) `img2dataset --url_list urls.parquet --input_format parquet --url_col url --caption_col caption --output_format webdataset --output_folder /kaggle/working/shards --processes_count 4 --thread_count 64 --image_size 336 --resize_mode keep_ratio`. (4) Commit the notebook so its output becomes an input or dataset.
- For Wikimedia Commons or Openverse, query their public JSON APIs with `requests` in the notebook (category or search terms), keep only URLs plus licence fields in a CSV, and feed that CSV to img2dataset. Respect each API's rate limits and User-Agent policy, and keep licence/attribution columns.
- For LAION, use only the re-released, safety-filtered Re-LAION metadata (from memory: the original LAION-5B was withdrawn in Dec 2023, and Re-LAION-5B was released in Aug 2024; not verified in this session). DataComp metadata is on the HF Hub under mlfoundations (from memory, unverified).
- The Colab rule against "file hosting/media serving" targets serving files to others, not downloading training data. Bulk scraping on free Colab is still a grey area; Kaggle is the safer host.

### Gaps
- No measured img2dataset throughput on Kaggle or Colab VMs was found.
- I did not verify the current availability, licence, or gating of LAION/Re-LAION/DataComp metadata on the HF Hub, nor the Wikimedia/Openverse API rate limits.

## 5. Persisting artefacts between sessions

### Takeaway
On Kaggle, everything in /kaggle/working (up to 20 GB) is saved with each committed notebook version. It can be attached to other notebooks or turned into a dataset or model. Off-platform, push checkpoints to a private HF repo. On Colab, mount Google Drive (needs re-authorising each runtime and counts against the Drive quota) or push to HF.

### Cited Findings
- /kaggle/working output (20 GB) is saved with the notebook version; everything else is wiped. — [gabrubuilds](https://gabrubuilds.com/guides/kaggle-free-gpu/); [Fastero](https://fastero.com/blog/kaggle-notebooks)
- The Kaggle CLI has Models, Model Variations and Model Variation Versions command groups for publishing to Kaggle Models from scripts or notebooks. — [Kaggle API README](https://github.com/Kaggle/kaggle-api/blob/main/docs/README.md)
- Colab: Drive mount requires granting access, usually on every new runtime. Drive per-user quotas apply, and buying Drive space does not enlarge the VM disk. — [Colab FAQ](https://research.google.com/colaboratory/faq.html)
- HF: free 100 GB private storage; `upload_folder`/`hf upload` handles large folders by auto-splitting commits. — [HF storage limits](https://huggingface.co/docs/hub/en/storage-limits)

### Inferences
- Suggested layout: three notebooks. (1) A data-builder notebook whose output is the dataset of shards. (2) A feature-extraction notebook whose output is the frozen-CLIP embeddings, `.npy`/parquet of a few hundred MB. (3) A training notebook that writes checkpoints to /kaggle/working and also to a private HF model repo or a Kaggle Model. Each attaches the previous one's output as input, so no data touches the laptop.
- Keep checkpoints small (save only the fine-tuned layers or head plus a LoRA if possible) to stay well under 20 GB and the roughly 500-file output cap.

### Gaps
- I found no current official numbers for Kaggle Models storage limits or privacy defaults.

## 6. Uploading the private 426 MB Telegram zip: minimum laptop work

### Takeaway
Upload the zip once through the browser to a new **private** Kaggle dataset ("New Dataset" > drag the zip > keep it private). This needs no Python or CLI on the slow laptop, and 426 MB is far below the 200 GB limits. Everything after that (unzipping, dedup, resizing, train/val split) happens inside Kaggle notebooks.

### Cited Findings
- Datasets created via the CLI are private by default, and the private quota is 200 GB per dataset and in total. — [Kaggle API datasets.md](https://github.com/Kaggle/kaggle-api/blob/main/docs/datasets.md); [Kaggle docs snippet](https://www.kaggle.com/docs/datasets)
- Dataset limit of 50 top-level files; a single zip avoids it. — [Kaggle docs snippet](https://www.kaggle.com/docs/datasets)
- The CLI route needs Python 3.11+ plus token setup (`kaggle auth login` or `KAGGLE_API_TOKEN`). — [Kaggle API README](https://github.com/Kaggle/kaggle-api/blob/main/docs/README.md)

### Inferences
- The browser upload is the minimum effort: one drag-and-drop of 426 MB with no tools installed. The CLI only pays off for repeated uploads.
- Kaggle extracts uploaded zips into a folder under /kaggle/input/<slug>/ (historical behaviour, not re-verified in 2026). The notebook can then read the images directly, read-only.
- Privacy: private datasets are visible only to the owner and explicit collaborators. Two traps: (a) a notebook made public that has a private dataset attached exposes its *outputs* (for example saved sample images or embeddings), and (b) do not create a public dataset from an output that contains Telegram images. Keep training notebooks private, or make sure outputs contain only model weights and metrics.
- Alternative with zero laptop upload: if the zip already exists in cloud storage you control (Google Drive, or a private HF dataset repo created earlier), fetch it inside the notebook with a token from Kaggle Secrets and re-upload with `kaggle datasets create`. Given the user's current state, the one-time browser upload is simpler.

### Gaps
- Kaggle's current statement on who can see private datasets (for example staff access under the ToS) was not fetched.

## 7. Colab free tier and alternatives

### Takeaway
Colab free gives a T4 "subject to availability", with sessions of at most 12 hours and unpublished, dynamic quotas. It is usable as a fallback but less predictable than Kaggle's 30 h a week. Lightning AI's free tier (about 50 GPU hours plus 50 GB persistent storage) is the strongest alternative. SageMaker Studio Lab closed to new users in July 2026, and Paperspace's free tier is weak.

### Cited Findings
- Colab: limits are "dynamic" and not published ("Colab does not publish these limits, in part because they can vary over time"). Free notebooks can run "for at most 12 hours", runtimes time out when idle, GPU types vary, and active interactive users are prioritised. — [Colab FAQ](https://research.google.com/colaboratory/faq.html)
- Colab idle timeout is reported as about 30-90 minutes by third parties. — [Colab FAQ / search summary](https://research.google.com/colaboratory/faq.html); [hivenet guide](https://www.hivenet.com/post/google-colaboratory-gpu-complete-guide-to-free-cloud-gpu-access-and-limitations)
- Consumer Colab turned off scheduled notebooks on 27 March 2026. Pro is $9.99/month and Pro+ $49.99/month; compute units expire after 90 days. — [Fastero: Kaggle alternatives (Nov 2026)](https://fastero.com/blog/kaggle-alternatives)
- Lightning AI: 50 free GPU hours (prices vary) plus up to 30 starting credits; one free Studio, restarted every 4 hours; 50 GB persistent storage. — [Fastero: Kaggle alternatives](https://fastero.com/blog/kaggle-alternatives)
- Paperspace (DigitalOcean): free M4000 GPU, which queues when busy; auto-shutdown after at most 6 hours; 5 GB persistent storage. — [Fastero: Kaggle alternatives](https://fastero.com/blog/kaggle-alternatives)
- SageMaker Studio Lab closed to new users on 30 July 2026; existing users keep 4-hour sessions. — [Fastero: Kaggle alternatives](https://fastero.com/blog/kaggle-alternatives)
- Hugging Face Spaces: creating compute Spaces requires a paid plan since mid-2026. — [Fastero: Kaggle alternatives](https://fastero.com/blog/kaggle-alternatives)

### Inferences
- Colab fallback workflow: `from google.colab import drive; drive.mount('/content/drive')` only for small artefacts. Pull data from HF (`snapshot_download`) or from Kaggle (`kaggle datasets download -p /content/data --unzip` with `KAGGLE_API_TOKEN` stored in Colab Secrets) straight into the VM's local disk. Reading thousands of small files from mounted Drive is slow.
- Lightning AI's persistent 50 GB disk avoids re-downloading data each session, which is useful if Kaggle quota runs out. Note that 50 GPU hours is a one-off or monthly credit (wording unclear), not a weekly allowance.

### Gaps
- Colab free VM disk size and RAM are not published officially (historically about 78-110 GB disk and 12-13 GB RAM, unverified).
- Lightning AI's exact free GPU type and whether the 50 hours renew monthly were not verified on lightning.ai itself.
- The alternative-platform figures come mostly from one third-party aggregator (Fastero) and should be spot-checked.
