"""Arithmetic grammar and constrained greedy decoding shared by all three models."""

import re
from functools import lru_cache
from string import ascii_uppercase

import torch

START = (0, 0, False)
CAP = 64


def terminal(state):
    d, a, pad = state
    return d == 0 and a > 0 and not pad


def transit(state, s, n):
    # a == 0 awaits an atom, -1 follows unary minus, 1..8 allow more digits,
    # 9 represents any completed unit. Only one optional ASCII space is allowed.
    d, a, pad = state
    for ch in s:
        if ch == " ":
            if pad or a < 0:
                return None
            if a > 0:
                a = 9
            pad = True
            continue
        pad = False
        if a <= 0:
            if ch == "-" and a == 0:
                a = -1
            elif ch == "(":
                d += 1
                a = 0
            elif ch in ascii_uppercase[:n] or ch == "0":
                a = 9
            elif ch in "123456789":
                a = 1
            else:
                return None
        elif ch == ")" and d:
            d -= 1
            a = 9
        elif ch in "+-*/":
            a = 0
        elif a < 9 and ch in "0123456789":
            a += 1
        else:
            return None
    return d, a, pad


class Syntax:
    def __init__(self, tok):
        assert tok.eos_token_id == 151645 and tok.pad_token_id == 151643
        self.tok = tok
        self.eos = tok.eos_token_id
        names = {}
        for token, i in tok.get_vocab().items():
            text = token.replace("Ġ", " ")
            if not re.fullmatch(r"[ A-Z0-9+*/()\-]+", text):
                continue
            if re.search(r"[A-Z][A-Z0-9]|[0-9][A-Z]|  ", text):
                continue
            # All references to the original tokenizer are checked, including spaces.
            assert tok.decode([i]) == text
            if any(
                transit(t, text, 26) is not None
                for t in ((32, 0, False), (32, 1, False), (32, 9, False))
            ):
                names[i] = text
        assert set(ascii_uppercase + "0123456789 ()+-*/") <= set(names.values())
        self.names = names
        self.ids = sorted([*names, self.eos])

        self.mask = lru_cache(maxsize=16384)(self._mask)

    def _mask(self, state, n):
        ok = [
            terminal(state) if k == self.eos else transit(state, self.names[k], n) is not None
            for k in self.ids
        ]
        assert any(ok)
        return torch.tensor(ok, dtype=torch.bool)

    def verify(self, ids, n):
        state = START
        for k in ids:
            state = transit(state, self.names[k], n)
            assert state is not None
        return terminal(state)


def prompt(tok, messages):
    assert messages[-1]["role"] == "user"
    return tok.apply_chat_template(
        messages, tokenize=True, enable_thinking=False, add_generation_prompt=True
    )


def layers(model):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model, base.lm_head


@torch.inference_mode()
def decode(model, syntax, queries, limit=CAP):
    # Only admissible rows of the language head can be selected. Project them in FP32.
    assert 0 < limit <= CAP
    model.eval()
    net, head = layers(model)
    device = head.weight.device
    assert head.bias is None
    vocab = torch.tensor(syntax.ids, device=device)
    weight = head.weight.index_select(0, vocab).float()
    encoded = [torch.tensor(q["tokens"]) for q in queries]
    n = len(encoded)
    width = max(len(x) for x in encoded)
    lengths = torch.tensor([len(x) for x in encoded])
    assert width + limit <= net.config.max_position_embeddings
    pad = syntax.tok.pad_token_id
    ids = torch.full((n, width), pad, dtype=torch.long)
    for i, x in enumerate(encoded):
        ids[i, -len(x) :] = x
    ids = ids.to(device)
    attn = (torch.arange(width)[None, :] >= width - lengths[:, None]).long().to(device)
    state = [START] * n
    result = [[] for _ in queries]
    stopped = [False] * n
    cache = None
    for j in range(limit):
        pos = (attn.cumsum(1) - 1).clamp_min(0)[:, -ids.shape[1] :]
        out = net(
            input_ids=ids,
            attention_mask=attn,
            position_ids=pos,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )
        cache = out.past_key_values
        logits = torch.nn.functional.linear(out.last_hidden_state[:, -1].float(), weight)
        mask = torch.stack([syntax.mask(s, q["dim"]) for s, q in zip(state, queries, strict=True)]).to(
            device
        )
        scores = logits.masked_fill(~mask, -torch.inf)
        values, jj = scores.max(dim=1)
        # One transfer to CPU per decode step. Reject non-finite projections.
        choice = torch.where(values.isfinite(), vocab[jj], -1).tolist()
        assert -1 not in choice, "nonfinite logits"
        for i, k in enumerate(choice):
            if stopped[i] or k == syntax.eos:
                assert terminal(state[i])
                stopped[i] = True
                choice[i] = pad
            else:
                state[i] = transit(state[i], syntax.names[k], queries[i]["dim"])
                assert state[i] is not None
                result[i].append(k)
        if all(stopped):
            break
        ids = torch.tensor(choice, dtype=torch.long, device=device).unsqueeze(1)
        attn = torch.cat((attn, (ids != pad).long()), dim=1)
    answers = []
    for q, ids, done in zip(queries, result, stopped, strict=True):
        assert len(ids) + int(done) <= limit and (done or len(ids) == limit)
        assert not done or syntax.verify(ids, q["dim"])
        text = syntax.tok.decode(ids)
        assert text == "".join(syntax.names[i] for i in ids)
        answers.append((text, ids, "stop" if done else "length"))
    return answers
