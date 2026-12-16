# ল্যাবের PC-তে বেঞ্চমার্ক চালানো

## ৫টা run, একটার পর একটা

প্রতিটা run একটা মাইলস্টোন। একটা শেষ হলে পরেরটা চালাবেন:

```
git pull
python benchmark/run1_data_classical.py
python benchmark/run2_forward.py
python benchmark/run3_inverse.py
python benchmark/run4_evaluate.py
python benchmark/run5_fdtd.py
```

| Run | কাজ | আনুমানিক সময় |
|---|---|---|
| run1 | preflight, smoke test, ডাটা snapshot আর 80/10/10 split লক, classical ML (ridge, k-NN, RF, extra trees, boosting, GP, k-NN lookup) | **শেষ: 48 মিনিট** (GP একাই প্রায় 28 মিনিট) |
| run2 | forward মডেল: MLP, ResMLP, 1D-CNN, SpecViT। প্রথমে প্রতিটা মডেলের 4টা setting validation-এ tuning, তারপর বাছাই করা setting দিয়ে বাকি 4 seed। শেষে tandem-এর surrogate বাছাই | **শেষ: 7 ঘণ্টা 44 মিনিট** |
| run3 | inverse মডেল: direct আর tandem (MLP, CNN, MetaViT), MDN, cVAE, দুটো ablation, প্রতিটা 5 seed-এ (মোট 50টা ট্রেনিং) | 14-20 ঘণ্টা |
| run4 | test সেটে মূল্যায়ন, data efficiency (10/25/50% ডাটা, 36টা ট্রেনিং), রিপোর্ট | 3-4 ঘণ্টা |
| run5 | Lumerical FDTD যাচাই: 50 target x 4 মডেল (প্রায় 200 simulation, শুরুতে 3টা sanity), তারপর চূড়ান্ত রিপোর্ট | প্রায় 7 ঘণ্টা (sweep-এর হার, ~2 মিনিট/simulation) |

run1 আর run2-এর সময় ল্যাবের PC-তে আসলে যা লেগেছে। বাকিগুলো ওই মাপা সময় থেকে অনুমান:

- run2-তে প্রতিটা ট্রেনিং (3000 epoch) লেগেছে: MLP ~4 মিনিট, ResMLP ~7, 1D-CNN ~18.5, SpecViT ~28 মিনিট।
- run3: tandem ট্রেনিংয়ে প্রতিটা ধাপে inverse মডেলের সাথে SpecViT surrogate-এর ভেতর দিয়েও হিসাব চলে। MetaViT প্রতি স্যাম্পলে SpecViT-এর চেয়ে প্রায় 20 গুণ বেশি হিসাব করে (101টা token বনাম 7টা)। তাই tandem MetaViT-এর প্রতিটা ট্রেনিং মোটামুটি 30-50 মিনিট, আর এরকম ট্রেনিং প্রতি seed-এ 3টা। সব মিলিয়ে প্রতি seed-এ প্রায় 3-4 ঘণ্টা। শুরুর প্রথম MetaViT ট্রেনিংয়ের লগে প্রতি 25 epoch-এর সময় দেখলেই মোট সময় বোঝা যাবে।
- run4: data efficiency-র 36টা ট্রেনিং ছোট ডাটায় হয়, তাই সময় ডাটার পরিমাণের অনুপাতে কম লাগে। এর সাথে test মূল্যায়নে আরও প্রায় 30 মিনিট।

- প্রতিটা run শুরুতে preflight চেক আর smoke test চালায়। Smoke test মানে পুরো পাইপলাইন 600 স্যাম্পল আর ছোট epoch-এ, ল্যাবের GPU-তে 1 মিনিটের কম (run3 আর run4-এ কয়েক মিনিট), যাতে কোডে bug থাকলে আগেই ধরা পড়ে।
- প্রতিটা ধাপ শেষে ফলাফল আর লগ নিজে থেকে GitHub-এ push হয়। run5 মাঝপথেও প্রতি 20টা simulation পর push করে।
- আগের run শেষ না হলে পরের run শুরুই হবে না, সাথে সাথে বলে দেবে।
- কোনো run-এ এরর হলে শুধু সেটাই আবার চালাতে হবে। আগের run-গুলোর কাজ নষ্ট হয় না।

## Epoch আর tuning

- Forward মডেল: 3000 epoch, AdamW। প্রথম 90 epoch warm-up, তারপর একটা লম্বা cosine decay, মাঝে কোনো restart নেই।
- প্রতিটা forward মডেল একই 4টা setting পায়: learning rate 1e-3 বা 3e-4, আর Fourier input encoding চালু বা বন্ধ। Dropout 0। Validation loss দেখে সেরা setting বাছাই হয়। Test সেট এই বাছাইয়ে কখনো ব্যবহার হয় না।
- Tandem-এর surrogate বাছাই হয় নিজে থেকে: যে forward মডেলের 5 seed-এর গড় validation loss সবচেয়ে কম, সেটা। SpecViT-ই রাখতে চাইলে config-এ `tandem_surrogate: specvit` দিন।
- Inverse মডেল: 1550 epoch (SGDR, ৫টা পূর্ণ cycle: 50+100+200+400+800)। Tandem মডেল এর উপর আরও 30 epoch warm-up পায়।
- সেরা checkpoint সবসময় বাছাই হয় validation loss দেখে।

## শুরুর আগে

1. run1-এর আগে `run_sweep.py` শেষ হতে হবে। `dataset/spectral_data.csv`-এ অন্তত 11000টা row লাগবে, না থাকলে preflight থামিয়ে দেবে।
2. venv চালু করুন। এতে CUDA-সহ torch, আর numpy, pandas, pyyaml, matplotlib, scikit-learn, scipy থাকতে হবে।
3. run5-এর আগে Lumerical অন্য কোনো কাজে ব্যস্ত থাকা চলবে না। root-এ `Silicon-on-MgF2-Metasurface.fsp` থাকতে হবে, অর্থাৎ যে ফাইল দিয়ে sweep হয়েছে সেটাই। run5 ফাইলটার একটা কপিতে কাজ করে, মূল ফাইল বদলায় না।
   শুরুতে run5 ডাটাসেটের ৩টা geometry আবার simulate করে দেখে, আগের স্পেকট্রাম হুবহু (R2 >= 0.99) ফেরত আসে কিনা। না এলে .fsp ভুল ধরে নিয়ে থেমে যায়।
4. PC যেন sleep-এ না যায়:
   ```
   powercfg /change standby-timeout-ac 0
   powercfg /change hibernate-timeout-ac 0
   ```
5. Terminal-এর ভেতরে mouse দিয়ে click করবেন না। ভুলে লেখা select হয়ে গেলে Esc চাপুন।

## লগ আর ফলাফল

- লগ: `benchmark/logs/run2_YYYYMMDD_HHMMSS/`। এখানে প্রতিটা ধাপের আলাদা `.txt` ফাইল থাকে, আর `pipeline.txt`-এ সারাংশ থাকে।
- সর্বশেষ অবস্থা: `benchmark/logs/latest_status.json`
- ফলাফল: `benchmark/results/`। চূড়ান্ত রিপোর্ট: `benchmark/results/report/report.md`
- মডেলের weight থাকে `benchmark/checkpoints/`-এ, আর ডাটার snapshot `benchmark/data/`-এ। এগুলো git-এ যায় না, তাই মুছবেন না।

## এরর হলে

Run সাথে সাথে থেমে যাবে, আর এরর হলে কিছু push হবে না।

1. Terminal-এ দেখানো লগ ফাইলটা পড়ুন।
2. পাঠিয়ে দিন:
   ```
   python benchmark/push_logs.py
   ```
3. ল্যাপটপে ঠিক করে push হলে ল্যাবে `git pull` দিন, তারপর একই run ফাইল আবার চালান। যেসব মডেল বা simulation আগেই শেষ হয়েছে সেগুলো আবার হবে না।

Ctrl+C দিয়ে থামালেও একই ফাইল আবার চালালে যেখানে থেমেছিল সেখান থেকে চলবে।

Option: `--no-smoke` দিলে smoke test বাদ যাবে, `--no-push` দিলে কিছু push হবে না।

## কড়া নিয়ম

Test-এর ফলাফল দেখার পর কোনো মডেল বা hyper-parameter বদলাবেন না। কোনো ফল খারাপ এলে আমাকে দেখান, কিন্তু নতুন setting দিয়ে আবার train করবেন না। Split একবার লক হয়ে গেলে CSV-র প্রথম 11000 row বদলালে পাইপলাইন এরর দেবে।
