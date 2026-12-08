# LMML Hackathon 2026

Solutions for the LMML 2026 (Sigmoid) tasks: one folder per country, one subfolder per task, each with its own
README. 46 tasks are here; 24 have a recovered flag, 21 pass their local checks (for those the flag is issued
by the platform's grader), 1 is below the bar.

## Highlights

- **[Algeria](03%20Algeria/01%20Here%20at%20your%20service/)**: LoRA fine-tune of an LLM (r=16, all projections), 6,723 generated training pairs, held-out dev set, exported to GGUF; passes every evaluator gate
- **[China](13%20China/01%20Carved%20in%20bones/)**: object detector (CenterNet-style) trained from scratch on 14,149 boxes; glyph counts decode the flag
- **[Vietnam](54%20Vietnam/01%20That%20isnt%20my%20shoe/)**: open-set image classifier: answers "unknown" for brands never seen in training
- **[Japan](30%20Japan/01%20City%20of%20Subtitles/)**: camera attribution of 145 photos from sensor noise (PRNU), then a word hidden in subtitle density
- **[Laos](32%20Laos/01%20Bad%20BOMB/)**: defect detection in images with no labels
- **[Costa Rica](16%20Costa%20Rica/01%20Pura%20Vida%20No%20PII/)**: PII redaction, privacy 1.000 on 5,800 synthetic items
- **[Egypt](19%20Egypt/01%20Always%20Valid%20No%20Excuses/)**: local LLM (Qwen3-1.7B, llama.cpp) that fixes its answers from a checker's feedback
- **[Panama](42%20Panama/01%20The%20Canal%20Knows%20Too%20Much/)**: found benchmark contamination in fine-tuning logs; honest accuracy 64% instead of 74%
- **[Estonia](21%20Estonia/01%20This%20Data%20Is%20Perfect/)**: found person-level leakage between train and test; true accuracy 77% instead of 94%

## All tasks

| country | task | result |
|---|---|---|
| Albania | [Looks like an anomaly](01%20Albania/01%20Looks%20like%20an%20anomaly/) | passes local checks; flag comes from the grader |
| South Africa | [Ngiyakuzwa](02%20South%20Africa/01%20Ngiyakuzwa/) | `SIGMOID_ULWAZI` |
| Algeria | [Here at your service](03%20Algeria/01%20Here%20at%20your%20service/) | passes local checks; flag comes from the grader |
| Angola | [The Waterline Replay](04%20Angola/01%20The%20Waterline%20Replay/) | `SIGMOID_MEM_KILAMBA` |
| Australia | [The Drunken Mario Adventures](06%20Australia/01%20The%20Drunken%20Mario%20Adventures/) | `SIGMOID_TANH` |
| Belgium | [Fry-ndship](07%20Belgium/01%20Fry-ndship/) | `SIGMOID_PREDICTION` |
| Bhutan | [The 300-Year Old Tiger Nest Painting](08%20Bhutan/01%20The%20300-Year%20Old%20Tiger%20Nest%20Painting/) | passes local checks; flag comes from the grader |
| Canada | [Two Solitudes](11%20Canada/01%20Two%20Solitudes/) | `SIGMOID_SNOWFLAKE` |
| China | [Carved in bones](13%20China/01%20Carved%20in%20bones/) | `SIGMOID_FENGSHUI` |
| Ivory Coast | [The Abidjan Transit Ledger](14%20Ivory%20Coast/01%20The%20Abidjan%20Transit%20Ledger/) | passes local checks; flag comes from the grader |
| Costa Rica | [Pura Vida No PII](16%20Costa%20Rica/01%20Pura%20Vida%20No%20PII/) | passes local checks; flag comes from the grader |
| Cuba | [If you know you know](17%20Cuba/01%20If%20you%20know%20you%20know/) | passes local checks; flag comes from the grader |
| Egypt | [Always Valid No Excuses](19%20Egypt/01%20Always%20Valid%20No%20Excuses/) | passes local checks; flag comes from the grader |
| Switzerland | [The Weak Layer](20%20Switzerland/01%20The%20Weak%20Layer/) | passes local checks; flag comes from the grader |
| Estonia | [This Data Is Perfect](21%20Estonia/01%20This%20Data%20Is%20Perfect/) | `SIGMOID_77` |
| Ethiopia | [The Azmari's Borrowed Melody](22%20Ethiopia/01%20The%20Azmari%27s%20Borrowed%20Melody/) | passes local checks; flag comes from the grader |
| Fiji | [Walu Season](23%20Fiji/01%20Walu%20Season/) | passes local checks; flag comes from the grader |
| Finland | [Pipes Leaks Graph](24%20Finland/01%20Pipes%20Leaks%20Graph/) | `SIGMOID_HOTLINE` |
| France | [Point par point](25%20France/01%20Point%20par%20point/) | `SIGMOID_NEURON` |
| Germany | [Black Box](26%20Germany/01%20Black%20Box/) | passes local checks; flag comes from the grader |
| Greece | [Just a siblings thing](27%20Greece/01%20Just%20a%20siblings%20thing/) | `SIGMOID_ARES` |
| India | [Twins Separated at Birth](28%20India/01%20Twins%20Separated%20at%20Birth/) | passes local checks; flag comes from the grader |
| Iceland | [What The Data](29%20Iceland/01%20What%20The%20Data/) | passes local checks; flag comes from the grader |
| Japan | [City of Subtitles](30%20Japan/01%20City%20of%20Subtitles/) | `SIGMOID_KAMI` |
| Kazakhstan | [Stamp of Disapproval](31%20Kazakhstan/01%20Stamp%20of%20Disapproval/) | `SIGMOID_SARSA` |
| Laos | [Bad BOMB](32%20Laos/01%20Bad%20BOMB/) | 28 picks; first grading 19/28 |
| United Kingdom | [Call My BLEUff](33%20United%20Kingdom/01%20Call%20My%20BLEUff/) | `SIGMOID_FRINDLOW` |
| Morocco | [The Dispatch Desk of Fez](34%20Morocco/01%20The%20Dispatch%20Desk%20of%20Fez/) | passes local checks; flag comes from the grader |
| Mexico | [Ruta de las Identidades](35%20Mexico/01%20Ruta%20de%20las%20Identidades/) | passes local checks; flag comes from the grader |
| Moldova | [Feather Stories](36%20Moldova/01%20Feather%20Stories/) | `SIGMOID_XWBPHD` |
| Mongolia | [Baa-rilliant task](37%20Mongolia/01%20Baa-rilliant%20task/) | `SIGMOID_RECALL` |
| Mozambique | [The Professor of Maputo Bay](38%20Mozambique/01%20The%20Professor%20of%20Maputo%20Bay/) | below the bar (52% vs 65%) |
| Nigeria | [The Gangan Never Lies](39%20Nigeria/01%20The%20Gangan%20Never%20Lies/) | `SIGMOID_TALKINGDRUM` |
| Norway | [The Nisse's Bad Shift](40%20Norway/01%20The%20Nisse%27s%20Bad%20Shift/) | passes local checks; flag comes from the grader |
| New Zealand | [The Braided River Run](41%20New%20Zealand/01%20The%20Braided%20River%20Run/) | passes local checks; flag comes from the grader |
| Panama | [The Canal Knows Too Much](42%20Panama/01%20The%20Canal%20Knows%20Too%20Much/) | `SIGMOID_DECONTAMINATION` |
| Papua New Guinea | [Bihainim Angkol](43%20Papua%20New%20Guinea/01%20Bihainim%20Angkol/) | passes local checks; flag comes from the grader |
| Portugal | [Douro Paradox](45%20Portugal/01%20Douro%20Paradox/) | `SIGMOID_DISTANCE_FROM_PORTO_KM` |
| Romania | [Shaken Still Standing](46%20Romania/01%20Shaken%20Still%20Standing/) | `SIGMOID_CONVOLUTION` |
| Rwanda | [The Drying Floor at Karongi](47%20Rwanda/01%20The%20Drying%20Floor%20at%20Karongi/) | `SIGMOID_CONVERGENCE` |
| Samoa | [Island Duel](48%20Samoa/01%20Island%20Duel/) | `SIGMOID_OCEANICWAYFINDING` |
| Senegal | [The Teranga FM Token Diet](49%20Senegal/01%20The%20Teranga%20FM%20Token%20Diet/) | `SIGMOID_TOKENDIET` |
| Spain | [Feliz Navidad](50%20Spain/01%20Feliz%20Navidad/) | `SIGMOID_CRUCIO` |
| USA | [Token Mystery](51%20USA/01%20Token%20Mystery/) | passes local checks; flag comes from the grader |
| Tanzania | [Please You Are So Delusional](52%20Tanzania/01%20Please%20You%20Are%20So%20Delusional/) | `SIGMOID_A69EE28C5B2214A9AD99` |
| Vietnam | [That isnt my shoe](54%20Vietnam/01%20That%20isnt%20my%20shoe/) | passes local checks; flag comes from the grader |

## Working in this repo

Each task goes in its own subfolder, e.g. `45 Portugal/01 Douro Paradox/`. Do `git pull --rebase` before pushing.

Datasets, audio/video and model weights are ignored (see `.gitignore`). If you really need one, `git add -f`.
GitHub max is 100 MB per file.
