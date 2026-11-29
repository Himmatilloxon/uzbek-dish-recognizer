# Web-scale, openly licensed and synthetic image sources for rare Uzbek / Central Asian / Russian dishes

Scope: 73-class dish classifier. The hardest classes have no dataset: dimlama, mastava, moshxorda, qozon-kabob, tandir-kabob, tuxum-barak, shivit-oshi, sumalak, halim, ganfan, chuchvara, naryn, olivye, grechka, gulyash, kotlet, blinchik, perashki. Plov, samsa, manti, lagman, shashlik, shurpa and beshbarmak need more photos. Everything must be free and as of late 2026. Researched 2026-11-22.

## Q1. Web-scale image-text corpora (LAION / Re-LAION, DataComp, COYO, CC3M/CC12M, WIT, RedCaps, YFCC100M), their status and how to query them

### Takeaway
Re-LAION-5B (Aug 2024) is the best web-scale source for this task. It has a multilingual subset where Russian captions such as "плов", "самса" and "лагман" can be matched by keyword. It is free and Apache-2.0, but gated on Hugging Face and research-only. The public knn.laion.ai CLIP-search service has been unreliable or down since January 2024, with reports still coming in October 2025, so treat it as unavailable. In practice you stream the parquet metadata (URL + caption) and filter by keyword, or build your own CLIP index over a pre-filtered subset. DataComp CommonPool (12.8B, CC-BY-4.0 metadata) and COYO-700M (CC-BY-4.0 metadata) are alternatives. Both are mostly English, so keyword yield for Uzbek dish names will be lower.

### Cited Findings
- **Re-LAION-5B release.** LAION released it on 2024-08-30 as a cleaned LAION-5B. It holds 5,526,641,167 text-link pairs under Apache 2.0, in two variants: *research*, and *research-safe* (which also drops most NSFW samples, p_unsafe > 0.45) — [LAION blog](https://laion.ai/blog/relaion-5b/)
- **What was removed.** 2,236 links matched IWF/C3P/Stanford hash lists (an upper bound, since many links are dead), and 399 links matching Human Rights Watch reports were also removed. The research variant drops about 1.1% of the original pairs (~65M) and research-safe about 3.0% (~176M) — [LAION blog](https://laion.ai/blog/relaion-5b/)
- **Access and terms.** Both variants sit behind gated access on Hugging Face: you submit your affiliation and consent. They are meant for research, especially academic basic research. LAION "strongly advise[s] AGAINST using the datasets in industrial settings" and advises against building end products from the data in its original form — [LAION blog](https://laion.ai/blog/relaion-5b/)
- **Subsets.** LAION-5B is split into laion2B-en, laion2B-multi (multilingual, where Russian captions would be) and laion1B-nolang — [LAION blog](https://laion.ai/blog/relaion-5b/)
- **Hugging Face repos.** The HF collections "re-laion-5b-research" and "re-laion-5b-research-safe" (updated 2025-10-20) include repos such as laion/relaion2B-en-research-safe and laion/relaion2B-multi-research-safe — [HF collection](https://huggingface.co/collections/laion/re-laion-5b-research-safe); [HF laion org](https://huggingface.co/laion)
- **Naming mismatch.** A community thread on HF points out that the blog links Re-LAION-5B-research to a repo named relaion2B-en-research — [HF discussion](https://huggingface.co/datasets/laion/relaion2B-en-research/discussions/1)
- **Why it was pulled.** The original LAION-5B was taken down after the Stanford CSAM study (Dec 2023) and came back online cleaned — [404 Media](https://www.404media.co/massive-ai-dataset-back-online-after-being-cleaned-of-child-sexual-abuse-material/); [TechCrunch](https://www.techcrunch.com/2024/08/30/the-org-behind-the-data-set-used-to-train-stable-diffusion-claims-it-has-removed-csam)
- **knn.laion.ai status.** The clip-retrieval GitHub has open issues "[laion5B is down] Create indices of other datasets to make the demo work" (#324, 2024-01-05, labelled important, 14 comments), "Cannot connect to https://knn.laion.ai/knn-service" (#379, 2024-04-08) and "Unable to Connect to https://knn.laion.ai/knn-service (Connection Timeout)" (#402, 2025-10-25) — [clip-retrieval issues](https://github.com/rom1504/clip-retrieval/issues)
- **Other projects hit the same outage.** Users of Adobe custom-diffusion, which depends on knn.laion.ai, reported "service address not found" and asked for alternatives — [custom-diffusion issue #75](https://www.GitHub.com/adobe-research/custom-diffusion/issues/75)
- **Self-hosting clip-retrieval.** clip-retrieval is MIT-licensed. It can compute CLIP embeddings, build an index and serve it with a small Flask backend, and its ClipClient takes a custom backend `url` — [PyPI clip-retrieval](https://pypi.python.org/pypi/clip-retrieval); [LAION H-14 index blog](https://laion.ai/blog/h14_clip_retrieval/)
- **DataComp CommonPool.** CommonPool has 12.8B image-text pairs from Common Crawl. Metadata (image URLs, captions, image-caption CLIP similarity scores, uid) is in parquet files in `mlfoundations/datacomp_pools` under CC-BY-4.0, with the xlarge pool in `mlfoundations/datacomp_xlarge`. Metadata is about 3 GB for small, 30 GB for medium and 300 GB for large, with npz files stored separately — [HF datacomp_pools README](https://huggingface.co/datasets/mlfoundations/datacomp_pools/blob/main/README.md); [DataComp GitHub](https://redirect.github.com/mlfoundations/datacomp); [DataComp paper](https://arxiv.org/pdf/2304.14108v4)
- **COYO-700M.** The HF card lists CC-BY-4.0 for the metadata and says each image or text remains under its own licence. It is sourced from Common Crawl and recommended for research — [HF kakaobrain/coyo-700m](https://huggingface.co/datasets/kakaobrain/coyo-700m)
- **COYO and YFCC licence makeup.** The Public Domain 12M paper describes COYO-700M as containing "copyrighted & opted-out images" and YFCC100M as "mixed CC licenses" — [PD12M paper](https://arxiv.org/html/2410.23144v1)
- **WIT (Wikipedia-based Image Text).** The original has more than 37M image-text associations in 108 languages. Wikimedia's HF release `wikimedia/wit_base` (CC-BY-SA-4.0, parquet) contains more than 6M images at 300 px, from nearly all captioned WIT images, and excludes images where a face covers more than 10% of the frame — [HF wikimedia/wit_base](https://huggingface.co/datasets/wikimedia/wit_base)

### Inferences
- **Querying Re-LAION multi (keyword).** You can stream the caption column of relaion2B-multi with `datasets` streaming or DuckDB `hf://` reads and regex-match dish words, for example: плов|палов|palov|osh|самса|somsa|манты|manti|лагман|lag'mon|шурпа|шашлык|бешбармак|мастава|димлама|чучвара|нарын|сумаляк|сумалак|халим|оливье|гречка|гуляш|котлет|блинчик|пирожк, plus English "uzbek pilaf". This runs inside a Kaggle notebook with internet on. You only pull text columns, not images, and then fetch the matched URLs with img2dataset. HF gating means you add an HF token as a Kaggle secret.
- **Expected yield and noise (Re-LAION).** Common dishes (plov, shashlik, lagman, manti, samsa, olivye, kotlet, blinchik, pirozhki, grechka, gulyash) should give hundreds to thousands of caption hits each, because Russian-language recipe and stock sites are heavily represented in Common Crawl. Expect a lot of noise: recipe-step photos, raw ingredients, menus, people, and dead links (often 30-50% for 2021-era URLs). Rare dishes (moshxorda, tuxum-barak, shivit-oshi, ganfan, halim, qozon-kabob, tandir-kabob) will likely yield single to low double digits, and Latin-script Uzbek words like "osh" and "naryn" are ambiguous. These are estimates; I found no measured counts.
- **Cleaning the hits.** After the keyword filter, re-rank by CLIP image-to-prototype similarity. Use the existing frozen-CLIP pipeline: embed the downloaded images and keep those near the class centroid of the current labelled set. This replaces the missing knn.laion.ai service.
- **DataComp and COYO.** They are mostly English. Useful for "pilaf", "dumplings", "pelmeni", "borscht"-style queries, and for a few generic classes. Expect low yield for Uzbek names.
- **Hosting your own kNN.** A full 5B kNN index (several TB) is infeasible on Kaggle. A self-hosted autofaiss/clip-retrieval index over a keyword-pre-filtered subset (around 10^5 images) is feasible on a T4.
- **CC3M, CC12M, RedCaps and YFCC100M.** No sources were checked this session. Inference only: CC3M/CC12M captions are hypernymised and English, and RedCaps is Reddit and English, so expect very low yield for these dishes. YFCC100M is Flickr up to 2014, which is better reached through the live Flickr API (Q2).

### Usefulness ratings (1-5)
| Source | Rating | Comment |
|---|---|---|
| Re-LAION-5B multi (keyword filter + CLIP rerank) | 4 | Best web-scale route to Russian-captioned dish photos. Gated and research-only; fine for coursework. Runs in Kaggle without a local download. |
| Re-LAION-5B en / LAION-Aesthetics | 2 | English only. Aesthetics is a subset that drops ordinary phone photos; only useful for plov, samsa and shashlik. |
| knn.laion.ai public kNN service | 1 | Down or unreliable since 2024; do not plan on it. |
| DataComp CommonPool | 2 | Huge and CC-BY metadata, but English-dominated and 300 GB+ of parquet for the large pool. |
| COYO-700M | 2 | Same issue, plus copyrighted and opted-out images. |
| WIT / wit_base | 2 | Clean and CC-BY-SA, but a few images per dish at most. Commons covers it better. |
| CC3M/CC12M, RedCaps | 1 | English and generic captions (not verified this session). |
| YFCC100M | 1-2 | Superseded by the live Flickr API (not verified this session). |

### Gaps
- I could not confirm whether the Re-LAION HF repos ship precomputed CLIP embeddings or kNN indices. The blog does not mention them.
- I could not confirm whether DataComp npz files contain raw CLIP L/14 embeddings or only similarity scores.
- I could not confirm whether knn.laion.ai was restored in 2026. The latest evidence (Oct 2025 issue) says it was still failing.
- I found no measured counts of dish-keyword hits in laion2B-multi.

## Q2. Openly licensed photo platforms and APIs (Wikimedia Commons, Openverse, Flickr, Unsplash, Pexels, Pixabay, iNaturalist, Open Images)

### Takeaway
Wikimedia Commons is the cleanest free source with explicit licences, and it has dedicated categories for several hard classes: Sumalak (63 files), Naryn (7), Laghman (18), Samsa (10) and Pilaf of Uzbekistan (49). The total is still small, tens per dish. Flickr's API with a CC-licence filter is the largest licensed pool. Openverse wraps Commons and Flickr in one API, but anonymous use is throttled. Pexels explicitly bans ML training. Unsplash restricts ML use. Pixabay forbids systematic mass downloads. iNaturalist is irrelevant. Open Images V7 has no Central Asian dish classes, only generic ones.

### Cited Findings
- **Wikimedia Commons, Category:Cuisine of Uzbekistan.** It has 66 files and 33 subcategories, including:
  - Food of Uzbekistan (16 subcategories, 49 files)
  - Pilaf of Uzbekistan (1 subcategory, 49 files)
  - Laghman (1 subcategory, 18 files)
  - Naryn (dish) (7 files)
  - Samsa (1 subcategory, 10 files)
  - Sumalak (63 files)
  - Soups and stews of Uzbekistan (1 subcategory, 6 files)
  - Dumplings of Uzbekistan (3 subcategories)
  - Meat dishes of Uzbekistan (4 subcategories, 2 files)
  - Salads of Uzbekistan (1 subcategory, 4 files)
  - Meals in Uzbekistan (32 files)
  - Food preparation in Uzbekistan (17 files)
  - Funchoza (2 files)

  — [Commons: Cuisine of Uzbekistan](https://commons.wikimedia.org/wiki/Category:Cuisine_of_Uzbekistan)
- **Commons, Category:Plov.** It is an empty redirect to Category:Pilaf. Pilaf has 62 files plus subcategories: Pilaf by country (16 subcategories), Osh palov (33 files), Pilaf making (12 files), Pilau (13), Chicken pilaf (4) and others — [Commons: Plov](https://commons.wikimedia.org/wiki/Category:Plov); [Commons: Pilaf](https://commons.wikimedia.org/wiki/Category:Pilaf)
- **Openverse limits.** Anonymous clients get 20 requests/min and 200/day per IP, and only the first 240 results of any search (12 pages of 20). Registered OAuth clients get higher limits. Exceeding a limit returns HTTP 429 — [Openverse auth & throttling docs](https://wordpress.github.io/openverse-api/reference/api/authentication_and_throttling.html); [Openverse GitHub #4324](https://github.com/WordPress/openverse/issues/4324); [Openverse 20-page cap post](https://make.wordpress.org/openverse/2022/08/11/openverse-api-results-constrained-to-20-pages/)
- **Openverse sources Flickr.** Openverse ingests Flickr through its provider API — [Openverse handbook: Flickr provider](https://make.wordpress.org/openverse/handbook/openverse-catalog/provider-api-flickr/)
- **Flickr licence filter.** `flickr.photos.search` accepts a `license` parameter (IDs 0-10, from `flickr.photos.licenses.getInfo`) — [Flickr API photos.search](https://flickr.com/services/api/flickr.photos.search.html); [R FlickrAPI docs](https://search.r-project.org/CRAN/refmans/FlickrAPI/html/getPhotoSearch.html)
- **Flickr rate limit.** It is commonly quoted as 3,600 queries/hour per non-commercial key, but only by a secondary aggregator. Flickr's own page just says access is limited per key — [APIs.io Flickr rate limits](https://apis.io/rate-limits/flickr/flickr-rate-limits/); [Flickr API ToS](https://www.flickr.com/services/api/tos/)
- **Pexels.** Its terms prohibit data mining and automated collection "for machine learning purposes", and using the API to collect content at scale "to train, fine-tune, evaluate, or otherwise develop ML/AI models or datasets" without explicit permission — [Pexels help 900005880463](https://help.pexels.com/hc/de-de/articles/900005880463); [Pexels help 27292485713945](https://help.pexels.com/hc/de-de/articles/27292485713945)
- **Unsplash.** Unsplash+ content (including metadata) cannot be used for ML/AI purposes. Unsplash help and API guidelines list training AI models and data mining as restricted uses — [Unsplash+ terms](https://unsplash.com/plus/terms); [Unsplash API guidelines](https://help.unsplash.com/api-guidelines/guideline-high-quality-authentic-experiences); [Unsplash terms](https://unsplash.com/terms)
- **Pixabay.** The API docs require 24-hour caching, say the API is for real human requests, and state that "systematic mass downloads are not allowed". Pixabay trains its own models on uploads, with an opt-out for uploaders — [Pixabay API docs](https://pixabay.com/api/docs/); [Pixabay privacy](https://pixabay.com/service/privacy/); [Pixabay terms](https://pixabay.com/service/terms/)
- **Open Images V7.** It has 600 (601 in Ultralytics' list) boxable classes. The food classes are generic, for example: Hamburger, Pizza, Hot dog, French fries, Sushi, Taco, Burrito, Pancake, Pasta, Salad, Sandwich, Submarine sandwich, Bread, Pastry, Baked goods, Cake, Doughnut, Waffle, Egg (Food), Fast food, Food. There is no Dumpling or Soup class — [Ultralytics open-images-v7.yaml](https://huggingface.co/spaces/079wing/yolov12/blob/main/ultralytics/cfg/datasets/open-images-v7.yaml); [FiftyOne Open Images V7](https://docs.voxel51.com/dataset_zoo/datasets/open_images_v7.html)

### Inferences
- **Commons API.** Use the standard MediaWiki API (`action=query&list=categorymembers&cmtype=file` recursing into subcategories, then `prop=imageinfo&iiprop=url|extmetadata` for licence and URL). It needs no key and works from Kaggle with internet on. Expected total for our hard classes is about 150-300 images: sumalak, naryn and samsa/lagman/plov are covered; mastava, dimlama, chuchvara, halim and ganfan may appear in the "Soups and stews" and "Dumplings" subcategories in small numbers; tuxum-barak, shivit-oshi and moshxorda are probably near zero. Commons also has Russian cuisine categories (olivye, pelmeni, blini, pirozhki) that were not checked this session. Noise is low, but there is bias toward museum or festival shots.
- **Flickr.** Search `text=` with Latin, Cyrillic and Uzbek spellings plus `license=1,2,3,4,5,6,9,10` (all CC and PD). This should give the largest licensed haul (hundreds for plov, samsa, shashlik and lagman from travel photographers), with moderate noise: market scenes, restaurants, people. A free key is needed. It runs in Kaggle.
- **Openverse.** One query covers Commons and Flickr with licence metadata. The 240-results-per-query cap and 200/day anonymous limit make it a discovery tool rather than a bulk source unless you register.
- **Pexels and Unsplash.** Excluded on terms (Pexels explicit; Unsplash restricted). For Pixabay, only light manual use fits the terms, and its stock catalogue has few Central Asian dishes.
- **iNaturalist.** Biodiversity observations only, irrelevant for prepared food (not separately sourced; general knowledge).

### Usefulness ratings (1-5)
| Source | Rating | Comment |
|---|---|---|
| Wikimedia Commons | 4 | Clean, licensed, free API, Kaggle-friendly. Small counts, but uniquely covers sumalak and naryn. |
| Flickr API (CC filter) | 4 | Largest licensed pool of real travel and food photos. Needs a key and limits are vague. |
| Openverse | 3 | Convenient aggregator (Commons + Flickr). Throttled and capped at 240 per query anonymously. |
| Pexels | 1 | ML training explicitly prohibited. |
| Unsplash | 1 | ML use restricted; few relevant images. |
| Pixabay | 1-2 | Mass download prohibited; few relevant images. |
| Open Images V7 | 1-2 | Only generic fast-food classes (hamburger, pizza, hot dog, fries); could help fast-food classes or negatives. |
| iNaturalist | 1 | Irrelevant. |

### Gaps
- Commons counts for the subcategories of "Dumplings of Uzbekistan", "Soups and stews" and "Food of Uzbekistan", and for the Russian-cuisine categories, were not enumerated.
- I could not verify Flickr's official current rate limit or whether its free/non-commercial key terms say anything specific about ML.
- The full Unsplash API Terms text on ML training for the free library was not read directly.

## Q3. Recipe and review sites, search engines, social media (povarenok.ru, eda.ru, russianfood.com, Yandex/Google Images, TripAdvisor, Instagram, YouTube, 2GIS/Yandex Maps)

### Takeaway
These hold by far the most photos of the hard dishes, especially Russian recipe sites for mastava, dimlama, chuchvara, kotlet, blinchik and pirozhki. But the images are copyrighted, and most site terms forbid automated scraping. For non-commercial coursework, the EU-style research text-and-data-mining (TDM) exception gives a defensible basis only in some jurisdictions. I found no sources on Russian or Uzbek TDM rules. A small, manual or rate-limited collection kept private, not redistributed, with URLs recorded, is the realistic path, and you should not publish the images.

### Cited Findings
- **EU research TDM exception.** EU DSM Directive Art. 3 requires Member States to allow reproductions for text and data mining by research organisations and cultural heritage institutions for scientific research. Art. 4 is a broader TDM exception that rightholders can opt out of — [Directive 2019/790 Art. 3](https://legislation.gov.uk/eudr/2019/790/article/3/data.pdf); [GRUR International](https://academic.oup.com/grurint/article/71/8/685/6650009)
- **Scope for AI training is contested.** One analysis argues Art. 3 excludes commercial developers and Art. 4 requires lawful access and no opt-out — [Stanford-hosted working paper](https://law.stanford.edu/wp-content/uploads/2026/10/EU-Law-WP-150-Hondza.pdf); [Cambridge analysis](https://www.cambridge.org/core/product/389D5BF88D969815291F2D6C5F0CCF5E/core-reader)
- **Contract terms and technical measures.** These can undercut the exception in practice; Art. 7(1) is meant to make overriding contract terms unenforceable — [Kluwer Copyright Blog](https://legalblogs.wolterskluwer.com/copyright-blog/securing-the-european-research-area-why-the-text-and-data-mining-exception-requires-overriding-mandatory-status-in-the-international-arena/)

### Inferences (not separately sourced this session; flag for verification)
- **Practical difficulty, by site:**
  - povarenok.ru, eda.ru and russianfood.com: static HTML, easy to scrape politely. Highest-quality images for Russian/Uzbek home dishes (mastava, dimlama, chuchvara, kotlet, gulyash, grechka, olivye, blinchik, pirozhki). Noise is recipe-step photos, which you can drop by taking only the final "hero" image.
  - Yandex/Google Images: no free official image-search API suitable for bulk use. Scraping is fragile, CAPTCHA-protected and against their terms. Fine for manual seed collection.
  - Instagram and TripAdvisor: login walls, aggressive anti-bot measures, and terms that prohibit scraping. Not practical.
  - YouTube thumbnails: fetchable by video ID from the public thumbnail CDN after a YouTube Data API search. The free quota is limited. Thumbnails carry text overlays and faces, so noise is high.
  - 2GIS/Yandex Maps restaurant photos: large Tashkent coverage, but unofficial APIs and terms that prohibit scraping, and photos are mostly interiors.
- **Usefulness ratings:**

  | Source | Rating | Comment |
  |---|---|---|
  | Russian recipe sites | 4 | Rare dishes covered, low noise; copyright and terms risk. Keep private and small. |
  | Yandex/Google Images (manual) | 3 | Good for seeding rare classes by hand. |
  | YouTube thumbnails | 2 | Noisy. |
  | 2GIS/Yandex Maps | 2 | Interiors and terms barriers. |
  | TripAdvisor, Instagram | 1 | Login walls and anti-bot measures. |

  The project already uses Telegram channel exports, which are similar to these sources and already integrated.

### Gaps
- I found no sources on Russian or Uzbek law on TDM or scraping, and none on the specific terms of use of povarenok.ru, eda.ru, russianfood.com, 2GIS or Yandex Maps.
- I did not verify the YouTube Data API quota figures.

## Q4. Synthetic data from open text-to-image models (SDXL, FLUX.1-schnell, SD3.5) for rare dishes

### Takeaway
The literature shows synthetic images help most in low-data and long-tail settings, and help most when combined with real data rather than replacing it. Several food-specific papers (ClusDiff on Food-101 / VFN-LT, a 2025 long-tailed food framework, a 2026 single-category food diffusion study) report accuracy gains. Gains shrink or reverse when synthetic images outnumber real ones, or when there is a domain gap. FLUX.1-schnell is Apache-2.0, the most permissive. A key risk for us is that base models may not know dishes like tuxum-barak or shivit-oshi, so prompts need visual descriptions or a LoRA trained on our few real photos.

### Cited Findings
- **He et al., ICLR 2023 ("Is synthetic data from generative models ready for image recognition?").** Text-to-image synthetic data improves classification in data-scarce (zero/few-shot) settings and works well for pre-training. The domain gap between synthetic and real data is the main limitation, and the authors propose ways to increase diversity and reduce noise — [arXiv 2210.07574](https://arxiv.org/abs/2210.07574v2); [GitHub CVMI-Lab/SyntheticData](https://github.com/CVMI-Lab/SyntheticData)
- **Sariyildiz et al., CVPR 2023 ("Fake it till you make it").** They built Stable Diffusion "ImageNet clones" from class-name prompts and trained classifiers from scratch, reaching 91.7% (ImageNet-100) and 70.3% (ImageNet-1K) top-5. Class-agnostic prompt alterations reduce semantic errors and increase diversity — [arXiv 2212.08420](https://arxiv.org/pdf/2212.08420); [CVPR 2023 paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Sariyildiz_Fake_It_Till_You_Make_It_Learning_Transferable_Representations_From_CVPR_2023_paper.pdf)
- **"Diversify, Don't Fine-Tune" (arXiv 2312.02253).** Naive use degrades performance once synthetic images outnumber real ones. Their diversification framework keeps improving results with synthetic data up to 6x ImageNet size, using a frozen off-the-shelf diffusion model — [arXiv 2312.02253](https://arxiv.org/html/2312.02253v2)
- **Trabucco et al. ("Effective Data Augmentation With Diffusion Models").** Diffusion-based augmentation for few-shot classification — [arXiv 2302.07944](https://arxiv.org/pdf/2302.07944)
- **Food-specific papers:**
  - ClusDiff (arXiv 2309.00199): generates food images on Food-101, and its synthetic images help with severe class imbalance in long-tailed food classification (VFN-LT) — [arXiv 2309.00199](https://arxiv.org/abs/2309.00199)
  - Koh et al. 2025 (arXiv 2506.01368): two-stage synthetic augmentation with pre-trained diffusion models, with better top-1 than previous methods on two long-tailed food benchmarks — [arXiv 2506.01368](https://arxiv.org/abs/2506.01368)
  - StyleGAN3 food synthesis (arXiv 2303.09005): adding synthetic samples improved food classification — [arXiv 2303.09005](https://arxiv.org/pdf/2303.09005.pdf)
  - MDPI Foods 2026 single-category food diffusion: augmentation raised accuracy from 95.65% to 96.20% (Food-101, VireoFood-172) — [MDPI Foods 15(3):443](https://www.mdpi.com/2304-8158/15/3/443)
- **FLUX.1-schnell licence.** The weights are Apache 2.0, and secondary summaries say personal, scientific and commercial use is allowed. The FLUX.1-dev non-commercial licence lets licensees use outputs for any purpose — [HF black-forest-labs/FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell); [Hyper-SD copy of FLUX dev license](https://huggingface.co/ByteDance/Hyper-SD/blob/main/LICENSE.md?code=true); [promptzone summary](https://www.promptzone.com/zuzanna_choi/flux-ai-license-key-insights-2g8d)
- **SD3.5 licence.** SD3.5 Large is under the Stability AI Community License, which is free for organisations under $1M annual revenue (secondary source) — [localaimaster](https://localaimaster.com/blog/local-image-model-licenses-commercial-use)

### Inferences
- **Recommendation for our rare classes.** Generate about 100-300 images per hard class. Mix them with real images, keeping real images at or above synthetic. Use varied prompts: plate, angle, lighting, background, home versus restaurant. Filter generations with our frozen-CLIP classifier or a CLIP-to-real-centroid threshold. Always evaluate on real-only held-out data, as the existing Telegram hold-out already does.
- **Prompt content.** Describe the dish visually rather than by name only. For example, shivit-oshi is "bright green dill-infused noodles topped with meat and vegetable stew", and tuxum-barak is "boiled square dumplings filled with egg, glossy, served with butter". Base models probably don't know many Uzbek dish names (not tested). Where real photos exist (≥15-20), a DreamBooth/LoRA fine-tune of SDXL on a T4 is possible but slow. Prompt-only generation is the practical default.
- **Kaggle T4 feasibility (16 GB):**
  - SDXL in fp16 runs (about 10-20 s per 1024 px image at about 30 steps).
  - FLUX.1-schnell (12B) needs CPU offload or a quantised variant (NF4/GGUF) to fit. It runs at 1-4 steps, so throughput is acceptable (roughly tens of seconds per image with offload).
  - SD3.5 Medium fits. SD3.5 Large needs offloading.
  - At about 15 s/image, 300 images x 18 classes is about 22 GPU-hours, which spans several Kaggle sessions (about 30 GPU-h/week quota).
  - All of this runs entirely inside Kaggle with no local download. Model weights pull from HF; SD3.5 and FLUX are gated, so you need an HF token.
- **Usefulness rating: 3.** Genuinely useful for classes with near-zero real data, and backed by the long-tail food literature. Risk of domain gap and of the model "not knowing" the dish, so it must be filtered and capped relative to real data.

### Gaps
- I did not read the primary text of the SD3.5 Community License clause on outputs or of the FLUX.1-schnell output terms. The Apache 2.0 weights licence implies no output restrictions, but this is not explicitly verified.
- I found no paper on synthetic data for Central Asian or other culturally specific dishes that base models don't know.
- I did not benchmark T4 throughput; the figures are estimates.
