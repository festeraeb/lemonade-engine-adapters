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

Then chat with it: `http://127.0.0.1:13305` in a browser, or `/api/v1/chat/completions` with the model `user.mymodel`.
The service runs as the user `lemonade` and cannot see `/home`: put models in a folder such as `/srv/models` that it may read.

## The engines

| Name | Engine | Cards | Model families |
|---|---|---|---|
| `burn-qwen4` | lemonade-burn, our own engine in Rust | one | Qwen 4 MoE (`qwen4exp`) |
| `burn-moe` | lemonade-burn, the build for older families | one | Qwen 3.6 MoE (`qwen35moe`), LFM2 MoE (`lfm2moe`) |
| `strata`, `strata-2` | Nauti-Strata | one, or one model over two; what does not fit stays in RAM | see "Families" |
| `llama`, `llama-2` | llama.cpp with the P100 patches of shinbunbun | one, or one model over two | what llama.cpp of October 2026 reads |

`lemonade-p100 add ... --engine NAME --card 1 --ctx 16384` chooses by hand. With two cards you can also run two models at once, one a card.

@@MEASURED@@

## Two servers

Install the packages on both. Each server answers for itself: two models at once, or the same model twice for more people.
One model over both servers is not part of this package.

## What leaves the machine

Nothing, once a model file is there: the engines listen on 127.0.0.1 only and Lemonade on 127.0.0.1:13305.
No engine keeps questions or answers on disk with these settings. If you open Lemonade to your network, set
`LEMONADE_API_KEY` in `/etc/default/lemond` first.
This is software for trying models. It is not a medical device, and nothing here was tested on medical texts.

## Take it off again

`sudo apt remove lemonade-engines-p100 lemonade-server`
