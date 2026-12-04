<h1 align="center">kllm: Claude Code, opencode మరియు ఏదైనా OpenAI క్లయింట్ కోసం ఉచిత GPU LLMలు</h1>

<p align="center"><b>మీ కోడింగ్ ఏజెంట్ ఆధారపడగల లోకల్ API గా, Kaggle ఉచిత GPUలపై Qwen మరియు ఏదైనా GGUF మోడల్‌ను రన్ చేయండి.</b></p>

<p align="center">
  <a href="../../README.md">English</a> · <b>తెలుగు</b>
</p>

> **గమనిక:** ఈ అనువాదం ఆంగ్ల [README](../../README.md) కంటే కొంత వెనుకబడి ఉండవచ్చు. (This translation may lag behind the English README.)

```bash
pipx install kllm-gateway   # or: uv tool install kllm-gateway, or the one-line installers below
kllm                        # opens the panel: paste your Kaggle token once
claude-kllm                 # Claude Code on a free 27B to 35B model, with its real context window
```

| | |
| --- | --- |
| **ఉచిత GPUలు, నోట్‌బుక్‌ను పర్యవేక్షించాల్సిన అవసరం లేదు** | మొదటి రిక్వెస్ట్ వచ్చినప్పుడు రిలే Kaggle నోట్‌బుక్‌ను ప్రారంభిస్తుంది, మరియు మీరు నిష్క్రియంగా (idle) ఉన్నప్పుడు దానిని ఆపివేస్తుంది. |
| **12 గంటల పరిమితి దాటిన సెషన్లు** | ముందుగానే కొత్త నోట్‌బుక్ ప్రారంభమవుతుంది; మీ సంభాషణ warm prompt cacheతో అక్కడికి మారుతుంది. |
| **Claude Code, opencode, Qwen Code, Codex** | `127.0.0.1:8080` వద్ద OpenAI మరియు Anthropic APIలు, మరియు ప్రతి టూల్ కోసం వన్-క్లిక్ సెటప్. |
| **ఏజెంట్ల బృందం** | Agents వర్క్‌స్పేస్ checkpoints, approvals మరియు guardrailsతో git worktreesలో హార్నెస్‌లను రన్ చేస్తుంది. |
| **2× T4 పై 256K కాంటెక్స్ట్** | Qwen3.6-35B షార్ట్ ప్రాంప్ట్‌లలో 70 tok/s, 209K వద్ద 43 tok/s వేగంతో పనిచేస్తుంది. లైబ్రరీలో 46 మోడల్స్ ఉన్నాయి, అలాగే Hugging Face నుండి ఏ GGUF మోడల్ అయినా వాడవచ్చు. |
| **కొలిచిన ఫలితాలు, ఊహలు కావు** | ఆరు వారాల్లో 15,481 రియల్ రిక్వెస్ట్‌లు, 98.95% విజయవంతం, 89.8% ప్రాంప్ట్ టోకెన్లు క్యాష్ నుండి అందించబడ్డాయి. |

## ఎలా ప్రారంభించాలి?

**౧. ఇన్‌స్టాల్ చేయండి** — ఒక్క కమాండ్‌తో ఇన్‌స్టాల్ చేసుకోండి. వన్-లైన్ ఇన్‌స్టాలర్లు [uv](https://docs.astral.sh/uv/) ద్వారా తమ సొంత Pythonను తీసుకువస్తాయి.

| మీ వద్ద ఉన్నది | రన్ చేయాల్సిన కమాండ్ |
| --- | --- |
| ఏమీ లేదు (Linux, macOS) | `curl -fsSL https://raw.githubusercontent.com/SANTHAN-KUMAR/kllm/main/install.sh \| sh` |
| ఏమీ లేదు (Windows) | `powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/SANTHAN-KUMAR/kllm/main/install.ps1 \| iex"` |
| uv | `uv tool install kllm-gateway` |
| pipx | `pipx install kllm-gateway` |
| pip | `pip install kllm-gateway` |

PyPIలో ఈ ప్యాకేజీ పేరు `kllm-gateway`. ఇది రెండు కమాండ్‌లను ఇన్‌స్టాల్ చేస్తుంది: `kllm` మరియు `claude-kllm`.

**౨. kllm ఐకాన్‌పై క్లిక్ చేయండి, లేదా `kllm` రన్ చేయండి.** ఈ రెండింటిలో ఏది చేసినా లోకల్ రిలే ప్రారంభమై మీ బ్రౌజర్‌లో కంట్రోల్ ప్యానెల్ తెరుచుకుంటుంది. మొదటిసారి రన్ చేసినప్పుడు ప్యానెల్ నాలుగు దశల సెటప్ చూపిస్తుంది: మీ Kaggle అకౌంట్‌ను జత చేయడం, ఒక మోడల్‌ను ఎంచుకోవడం, ఒక టూల్‌ను కనెక్ట్ చేయడం, హలో చెప్పడం. వన్-లైన్ ఇన్‌స్టాలర్లు మీ డెస్క్‌టాప్ మరియు యాప్ మెనూలో ఐకాన్‌ను ఉంచుతాయి; pip, pipx లేదా uv ఇన్‌స్టాల్ తర్వాత `kllm shortcut` ద్వారా దానిని జోడించవచ్చు.

<p align="center">
  <img src="../assets/panel-welcome.png" alt="The kllm panel's first-run page: open your Kaggle settings, verify your phone, create a token, then paste it or drop kaggle.json" width="92%">
</p>
<p align="center"><sub>మొదటి రన్: ప్యానెల్ మీ Kaggle సెట్టింగ్స్‌కు లింక్ చూపిస్తుంది మరియు టోకెన్‌ను పేస్ట్ చేయడానికి లేదా <code>kaggle.json</code> ఫైల్‌ను డ్రాప్ చేయడానికి అనుమతిస్తుంది. ఏ ఫైల్‌నూ ఎడిట్ చేయాల్సిన అవసరం లేదు.</sub></p>

మీకు ఫోన్ నంబర్ ధృవీకరించబడిన (verified) Kaggle అకౌంట్ అవసరం, ఎందుకంటే Kaggle ధృవీకరించిన అకౌంట్లకు మాత్రమే GPUలను ఇస్తుంది. మీ సిస్టమ్‌లో `~/.kaggle/kaggle.json` ఇప్పటికే ఉంటే, kllm దానిని గుర్తించి టోకెన్ పేస్ట్ చేసే దశను దాటవేస్తుంది.

**౩. ఉపయోగించండి.**

```bash
claude-kllm                                  # Claude Code on the default model
kllm update                                  # upgrade when a new version is out (kllm tells you)
kllm uninstall                               # remove kllm completely (shows the list first)
opencode -m kllm/qwen3.6-35b-abliterated     # opencode
kllm down                                    # stop the GPU when you are done, to save quota
```

ఏ GPU రన్ అవ్వకపోతే మొదటి రిక్వెస్ట్ ఒక GPUను ప్రారంభిస్తుంది. Kaggle నోట్‌బుక్ బూట్ అయ్యి మోడల్ డౌన్‌లోడ్ అయ్యే వరకు కోల్డ్ స్టార్ట్‌కు సుమారు 8 నుండి 10 నిమిషాలు పడుతుంది. రిక్వెస్ట్ వేచి ఉండి, ఆ తర్వాత దానంతట అదే కొనసాగుతుంది.

## Claude Code, opencode లేదా నా సొంత కోడ్‌ను ఎలా కనెక్ట్ చేయాలి?

రిలే `http://127.0.0.1:8080` వద్ద OpenAI మరియు Anthropic API రెండింటినీ మాట్లాడుతుంది. మీ సొంత మెషీన్ నుండి వచ్చే రిక్వెస్ట్‌లకు ఎలాంటి API కీ అవసరం లేదు.

| టూల్ | ఎలా కనెక్ట్ చేయాలి |
| --- | --- |
| Claude Code | `claude-kllm` రన్ చేయండి, ఇది మీ కోసం మోడల్ మరియు అసలైన కాంటెక్స్ట్ విండోను సెట్ చేస్తుంది |
| opencode, Qwen Code, Codex CLI, Gemini CLI, Antigravity, Cursor | ప్యానెల్‌లోని **Connect** పేజీ వాటి కాన్ఫిగ్‌ను రాస్తుంది మరియు Undo కోసం బ్యాకప్‌ను ఉంచుతుంది |
| ఏదైనా OpenAI క్లయింట్ | base URL `http://127.0.0.1:8080/v1`, model `kllm` (ప్రస్తుతం రన్ అవుతున్న మోడల్) |
| ఏదైనా Anthropic క్లయింట్ | `ANTHROPIC_BASE_URL=http://127.0.0.1:8080` |
| Open WebUI | [Open WebUIతో kllm ఉపయోగించడం](../../docs/open-webui.md) చూడండి |

మీ సొంత కోడ్ నుండి ఇది ఒక సాధారణ chat call లాగా పనిచేస్తుంది:

```python
from openai import OpenAI

client = OpenAI(base_url="[http://127.0.0.1:8080/v1](http://127.0.0.1:8080/v1)", api_key="local")
reply = client.chat.completions.create(
    model="kllm",
    messages=[{"role": "user", "content": "Write a SQL query for the 5 newest orders."}],
)
print(reply.choices[0].message.content)
```

మీ నెట్‌వర్క్‌లోని ఇతర డివైజ్‌లు లేదా పబ్లిక్ URL, ప్యానెల్ Settingsలో కనిపించే gateway key ఉపయోగించి ఇదే APIని వాడుకోవచ్చు. వివరాలకు [Configuration](../../docs/configuration.md) చూడండి.

## నా కోడ్ మరియు నా Kaggle టోకెన్ సురక్షితమేనా?

- **మీ Kaggle టోకెన్ మీ PCలోనే ఉంటుంది**, మీ యూజర్ ఫోల్డర్‌లో భద్రంగా ఉంటుంది. kllm దానిని మీ మెషీన్ నుండి Kaggle APIని కాల్ చేయడానికి మాత్రమే ఉపయోగిస్తుంది; అది ఎప్పుడూ నోట్‌బుక్‌లో ఉంచబడదు లేదా మరెక్కడికీ పంపబడదు.
- **మీ ప్రాంప్ట్‌లు మీ నోట్‌బుక్‌కు మాత్రమే వెళ్తాయి**, ప్రతి నోట్‌బుక్‌కు ప్రత్యేకమైన API keyతో రక్షించబడిన టన్నెల్ ద్వారా ప్రయాణిస్తాయి.
- **నోట్‌బుక్ చిరునామా సీల్ చేయబడి ఉంటుంది.** నోట్‌బుక్ తన టన్నెల్ URLను [ntfy.sh](https://ntfy.sh) ద్వారా మీ PCలో రూపొందించబడిన సీక్రెట్‌తో ఎన్‌క్రిప్ట్ చేసి, సంతకం చేసి పంపుతుంది; కాబట్టి ఎవరూ దానిని చదవలేరు లేదా నకిలీ URLను మార్చలేరు.
- **ప్యానెల్ లోకల్‌గా మాత్రమే పనిచేస్తుంది.** ఇతర మెషీన్ల నుండి వచ్చే రిక్వెస్ట్‌లకు gateway key అవసరం మరియు అవి కేవలం model APIని మాత్రమే చేరుకోగలవు.

kllm మీ Kaggle అకౌంట్ మరియు దాని ఉచిత కోటాను ఉపయోగిస్తుంది. ఒక వ్యక్తికి ఒక అకౌంట్ మాత్రమే అనుమతించే [Kaggle నిబంధనలు (Terms of Service)](https://www.kaggle.com/terms) పాటించండి. kllm అనేక అకౌంట్లను నిర్వహించగలదు (ఉదాహరణకు ప్రతి సభ్యుడు తమ సొంత అకౌంట్‌ను జత చేసే ఒక బృందం), కానీ మీరు ఏ అకౌంట్లను జత చేస్తారనేది మీ బాధ్యత.
