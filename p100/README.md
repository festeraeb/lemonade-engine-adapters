# Lemonade for Tesla P100 cards (Debian 13)

Unofficial: not a release of AMD, NVIDIA or the Lemonade project. Two packages:

| Package | What is in it |
|---|---|
| `lemonade-server` | Lemonade 2026.52.0 with our engine adapter: Lemonade can start any engine that a small JSON file describes |
| `lemonade-engines-p100` | three engines built for the P100, their descriptions, and the helper `lemonade-p100` |

Needs: Debian 13 (trixie), an NVIDIA driver from 550 to 580 (580 is the last one that knows the P100), 16 GB cards.
No CUDA toolkit is needed. Model files are not included.

## Start

```
sudo apt install ./lemonade-server_*.deb ./lemonade-engines-p100_*.deb
lemonade-p100 check                          # driver, cards, engines, service
lemonade-p100 which /srv/models/MODEL.gguf   # which engine suits the file
lemonade-p100 add mymodel /srv/models/MODEL.gguf --load
```

Then chat with it: `http://127.0.0.1:13305` in a browser, or `/api/v1/chat/completions` with the model `mymodel`.
The service runs as the user `lemonade` and cannot see `/home`: put models in a folder such as `/srv/models` that it may read.

## The engines

| Name | Engine | Cards | Model families |
|---|---|---|---|
| `strata`, `strata-2` | Nauti-Strata | one, or one model over two; what does not fit stays in RAM | Qwen 4 MoE, Qwen 3.6 MoE, Inkling 2 (one card only), LFM2 MoE, Gemma 4 MoE |
| `llama`, `llama-2` | llama.cpp 0.6.0 with the P100 patches of shinbunbun | one, or one model over two | most families up to October 2026; not files with the tokenizers of Qwen 4, Inkling 2 or Muse Glimmer |
| `burn-qwen4` | lemonade-burn, our own engine in Rust | one | Qwen 4 MoE |
| `burn-moe` | lemonade-burn, the build for older families | one | Qwen 3.6 MoE up to about 11 GB |

`which` and `add` choose the engine from the measurements below, and say no, with the reason, where a file and an engine do not go together.
`lemonade-p100 add ... --engine NAME --card 1 --ctx 16384` chooses by hand.

## Measured

25 December 2026, these packages on a clean Debian 13, driver 580.196.11, the P100 limited to 180 W (it is a 250 W card), context 6144.
Speeds are tokens per second: writing an answer of 200 to 400 tokens, and reading a question of about 2,200 to 2,800 tokens.
"Two cards" is one P100 and one Tesla T10: we had no second P100 in that machine, so two P100s will give other numbers.

| Model file | Size | Engine | Cards | Writes | Reads |
|---|---|---|---|---|---|
| Qwen4-35B-A3B UD-IQ2_M | 25 GB | `strata` | one | 68 | 443 |
| | | `burn-qwen4` | one | 37 | 256 |
| Qwen4-35B-A3B UD-Q4_K_XL | 34 GB | `strata` | one, the rest in RAM | 55 | 411 |
| | | `strata-2` | two | 81 | 558 |
| Ornith 1.5 35B-A3B Q4_K_M (Qwen 3.6 family) | 20 GB | `strata` | one, the rest in RAM | 57 | 438 |
| | | `strata-2` | two | 92 | 581 |
| | | `llama-2` | two | 73 | 472 |
| Qwen3.6-14B-A3B Q6_K (a fine-tune) | 11 GB | `strata` | one | 107 | 652 |
| | | `llama` | one | 58 | 606 |
| | | `burn-moe` | one | 56 | 471 |
| LFM2.5-24B-A2B Q4_0 | 13 GB | `llama` | one | 111 | 566 |
| | | `strata` | one | 105 | 683 |
| Gemma 4 26B-A4B IQ4_XS | 13 GB | `llama` | one | 67 | 512 |
| | | `strata` | one | 54 | 588 |
| Inkling 2 Mini UD-Q4_K_XL | 16 GB | `strata` | one | 37 | 280 |
| Hermes 3 8B Q5_K_M | 5 GB | `llama` | one | 46 | 630 |

Each line was asked four questions with known answers. All were right, except that the 14B fine-tune named "Canada" as the capital
of Canada on all three engines alike. Four questions show that an engine works with a file; they do not say how good a model is.

What did not work, and is therefore refused: Inkling 2 with `strata-2` (a wrong, endless answer to the long question on this pair of cards)
and LFM2.5-24B with `burn-moe` (out of card memory on the long question).

The first start of a large file is slow while it is read from disk: 109 seconds for the 34 GB file over two cards.

Two models at once, one per card, does not work with Lemonade's standard setting: it keeps one chat model loaded and swaps them. We have not yet
tested the setting that allows more.

Not tested: a real 550 driver (Strata and `burn-qwen4` ran with the driver made to report CUDA 12.4; `llama` did not get this check), two P100s together, cards inside Docker.

## In Docker

Put both `.deb` files beside the `Dockerfile` (in `/usr/share/doc/lemonade-engines-p100`), then:

```
docker build -t lemonade-p100 .
docker run -d --name lemonade --gpus all -p 127.0.0.1:13305:13305 -v /srv/models:/srv/models:ro -v lemonade-state:/var/lib/lemonade lemonade-p100
docker exec lemonade lemonade-p100 check
```

The machine needs NVIDIA's container toolkit, as for any container that uses the cards.

## Two servers

Install the packages on both. Each server answers for itself: a different model on each, or the same model twice for more people.
One model over both servers is not part of this package.

## What leaves the machine

Once a model file is there, nothing by itself: the engines listen on 127.0.0.1 only and Lemonade on 127.0.0.1:13305.
Lemonade's network announcement and its check for newer models at every start are on in the official package and off in this one.
Lemonade still goes to the internet when you ask it to, for example to search for or download a model.
If you keep the settings of an earlier Lemonade, they win. Turn both off there:
`lemonade config set broadcast=false auto_check_model_updates=false`

No engine keeps questions or answers on disk with these settings. If you open Lemonade to your network, set
`LEMONADE_API_KEY` in `/etc/default/lemond` first.
This is software for trying models. It is not a medical device, and nothing here was tested on medical texts.

## How it was built

`lemonade-server` is Lemonade v2026.52.0 with `lemonade-2026.52.0.patch` (our engine adapter and a fix for failed loads), built with the project's own
Debian files, cpp-httplib built in. In `defaults.json`, `broadcast` and `auto_check_model_updates` are false.
`lemonade-engines-p100` is put together by `build-deb.sh`. The patch and the script are in the branch `karik` of
https://github.com/festeraeb/lemonade-engine-adapters. Report problems with these packages there, not to the Lemonade project.

## Take it off again

`sudo apt remove lemonade-engines-p100 lemonade-server`
