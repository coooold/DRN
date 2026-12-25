.DEFAULT_GOAL := $(if $(wildcard evolution/live/model.npz),instruct,help)
PYTHON := .venv/bin/python

.PHONY: smoke instruct demo play stats help

instruct:
	@exec "$(PYTHON)" -m drn.instruct --interactive

demo:
	@printf '%s\n' 'Does the scarf have a warm color if it is red?' \
	    'Is this number even: 42?' 'Is this number odd: 42?' | \
	    "$(PYTHON)" -m drn.instruct --interactive

play:
	@exec "$(PYTHON)" -m drn play

stats:
	@exec "$(PYTHON)" -m drn stats

help:
	@printf '%s\n' 'make instruct         用最新封存模型交互输入英文指令（只读）' \
	    'make demo             用最新模型运行三条示例（只读）' \
	    'make play             实时逐字发声试玩（只读）' \
	    'make stats            查看最新封存模型的元数据（只读）'
	@printf '%s\n' 'make smoke            在临时网络上检查 Metal，不需要模型或语料'

smoke:
	@"$(PYTHON)" -m unittest discover -s tests -v
