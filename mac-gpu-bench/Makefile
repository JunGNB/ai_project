BIN := output/build/macgpu
SRC := $(wildcard src/*.swift)
REPORT := output/reports/REPORT.md
# 模块缓存落在 output/build/（已 gitignore）：避免写系统缓存目录，
# 在受限沙箱 / CI 里也能编译，且不污染全局 clang/swift 模块缓存。
MCACHE := output/build/mcache
CCACHE := output/build/ccache
SWIFT_FLAGS := -O -whole-module-optimization -module-cache-path $(MCACHE) -Xcc -fmodules-cache-path=$(CCACHE)

all: $(BIN)

$(BIN): $(SRC)
	@mkdir -p output/build $(MCACHE) $(CCACHE)
	@swiftc $(SWIFT_FLAGS) $(SRC) -o $(BIN).tmp && mv $(BIN).tmp $(BIN)
	@echo "built $(BIN)"

# 唯一入口：全套测试（= ./macgpu）
run: $(BIN)
	@./macgpu

# 用最近一次结果重新生成报告
report:
	@mkdir -p output/reports
	@python3 tools/report.py -o $(REPORT)

selfcheck: $(BIN)
	@./macgpu selfcheck

# 框架/NAX 实测（MLX，需装 mlx/oMLX）：真实推理通路，★ prefill 推荐据此（默认 run 即含）
framework:
	@mkdir -p output/results
	@python3 tools/framework_probe.py --shapes 2048,4096,6144 --groups 64 --json output/results/framework.json

# 默认推理实测 + 硬件表征（compute/gemm/quant/lib/stream）
run-advanced: $(BIN)
	@./macgpu run --advanced

# 文档与实现一致性（口径表、JSON 字段、目录约定）
docs:
	@python3 tools/docs_contract.py

test:
	@bash tests/smoke.sh

# 只清编译产物；结果与报告保留
clean:
	@rm -rf output/build
	@echo "cleaned output/build"

# 连结果和报告一起清
distclean: clean
	@rm -rf output/results output/reports
	@echo "cleaned output/"

.PHONY: all run report selfcheck framework run-advanced docs test clean distclean
