# Running MiniCPM5-15B-A2.5B on iPhone

MiniCPM5-15B-A2.5B is a text-only MoE model: 15B parameters in total, about 2.5B active per token, with a thinking mode. It runs entirely on the iPhone, and the conversations stay on the device. On iOS we recommend the quantized version.

## 1. Requirements

|Item|Requirement|
|---|---|
|OS|iOS 16 or later|
|Memory|**≥ 8 GB** for Memory saver mode; **≥ 12 GB** recommended for Fastest mode|
|Storage|At least **10 GB** free (the model is about 6.8 GB)|
|Platform|iOS only for now; Android and HarmonyOS apps do not support this model yet|

Measured on iPhone 18 Pro Max (12 GB), Q3_gud, context window 8K:

|Inference mode|Prompt tokens|Generated tokens|Context used|Prefill|Decode|App memory (peak)|
|---|---|---|---|---|---|---|
|Memory saver|57|128|~0.2K|~58 tokens/s|~30 tokens/s|3.1 GB|
|Memory saver|3,049|512|~3.6K|~316 tokens/s|~28 tokens/s|3.1 GB|
|Fastest|59|128|~0.2K|~279 tokens/s|~52 tokens/s|0.3 GB + 6.8 GB mapped|
|Fastest|5,763|1,024|~6.8K|~557 tokens/s|~44 tokens/s|0.4 GB + 6.8 GB mapped|

App memory is the peak memory iOS counts for the app (`phys_footprint`). In Fastest mode the model file is mapped and kept in the system's file cache, which is not counted for the app but still uses the phone's memory.

## 2. Install the app

**Option 1: TestFlight (recommended)**

1. Install [TestFlight](https://apps.apple.com/app/testflight/id899247664) from the App Store.
2. On the iPhone, open [https://testflight.apple.com/join/yNKyFZwW](https://testflight.apple.com/join/yNKyFZwW), download and install.
3. Open **MiniCPM-V Demo** from the home screen.

**Option 2: Build from source**

Follow the README of [MiniCPM-V-Apps](https://github.com/OpenBMB/MiniCPM-V-Apps) and build the app with Xcode.

## 3. Download the model

1. Open the app and tap **⚙︎ (Settings)** in the top-right corner of the home screen.
2. Under **Language Models**, tap **MiniCPM5-15B-A2.5B Q3_gud** to open the model page. This is the model [`MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF) on Hugging Face / ModelScope. Q3_gud is a mixed quantization: the routed experts are 3-bit (Q3_K) and the rest of the model is 4-bit or 6-bit (Q4_K / Q6_K).
3. Tap **Download All (~6.8 GB)**.
4. When the download finishes, tap **Use This Model**. The model loads when you go back to the home screen. The first load takes from a few seconds up to about fifteen seconds.

Once loaded, the model shows **In Use** in the list:

![config select model](../../../assets/minicpm5/minicpm5-15b-a2.5b/config_select_model_en.PNG)

## 4. Usage

### 4.1 Inference mode

Choose it in **Settings → Features → Inference mode**. Both modes use the same model file.

|Mode|What it does|Best for|
|---|---|---|
|**Memory saver** (default)|Reads only the experts each step needs from flash; the app uses about 3 GB of memory|All supported devices|
|**Fastest**|Maps the whole model into memory and lets the system manage it|Devices with 12 GB of RAM or more|

The model reloads automatically after you switch.

![config select inference mode](../../../assets/minicpm5/minicpm5-15b-a2.5b/config_select_inference_mode_en.PNG)

On devices without enough memory (for example iPhone 17 with 8 GB of RAM), **Fastest** is shown in red and marked "not recommended on this device".

### 4.2 Expert predictor

**Settings → Features → Expert predictor** is on by default and appears in Memory saver mode.

With it on, the app predicts which experts the next layer will need and loads them early, which usually makes generation faster. It only affects speed. Without a predictor, the app uses its default way of prefetching.

### 4.3 Chat and thinking mode

Go back to the home screen, type a question and tap send.

- **Thinking mode:** tap **Think** next to the input box (it turns blue). The model then writes out its reasoning before the answer. Answers are more careful but take longer.
- **Speed display:** turn on **Show P/D speed** in **Settings → Features** to show prefill (reading your question) and decode (writing the answer) speed under each answer.

![chat page](../../../assets/minicpm5/minicpm5-15b-a2.5b/chat_page_en.PNG)

### 4.4 Context length

One conversation holds about **8,000 tokens** in total, counting questions, reasoning and answers, earlier turns included. When it is full, the app shows "The context is full. Start a new chat to continue." Tap 🗑 in the top-right corner of the home screen to clear the chat and continue.

## 5. FAQ

**Q: Why is it much slower on iPhone 17 (8 GB of RAM)?**

In Memory saver mode, experts are read from flash. A phone with 8 GB of RAM has little memory left for the system cache, so most experts have to be read from flash every time. Generation runs at about 10 tokens/s, roughly one third of the speed of a 12 GB device in the same mode.

**Q: Can I use Fastest mode on iPhone 17 (8 GB of RAM)?**

Not recommended. The model is about 6.8 GB; together with what iOS and the app itself use, that is more than an 8 GB phone has available. The system is likely to close the app while loading or on the first reply, and the phone may even restart. Use Memory saver mode.

**Q: I picked Fastest and now the app closes right after it opens. What do I do?**

Open the app again, go to **Settings → Features → Inference mode**, and switch back to **Memory saver**.

**Q: The answer stopped half-way and says the context is full.**

The conversation has used up its ~8,000 tokens. Tap 🗑 in the top-right corner of the home screen to clear it and ask again. Thinking mode fills the context faster.

**Q: The model download was interrupted.**

Open the model page and tap download again; it resumes. If it keeps failing, tap the **Re-download** button (↻) in the top-right corner of the model page to delete the partial files and start over.

**Q: Do I need an internet connection?**

Only to download the model. After that, everything runs locally on the phone.

**Q: Answers sometimes mix languages or contain odd words.**

The phone runs a quantized version of the model (3-bit experts, 4-/6-bit for the rest). In long conversations or with thinking on, it can occasionally mix languages. Start a new chat and ask again.







