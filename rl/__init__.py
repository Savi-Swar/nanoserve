"""GRPO post-training with nanoserve as the rollout engine (docs/rl_plan.md).

The loop is written here rather than taken from a trainer library
(DECISIONS.md, D-S-2): tasks.py (prompts, answer checking, rewards),
grpo.py (advantages and the policy loss), rollout.py (nanoserve and
Hugging Face generate behind one interface), sync.py (trainer weights into
the running engine), train.py (the loop).
"""
