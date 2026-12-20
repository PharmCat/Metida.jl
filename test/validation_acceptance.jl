################################################################################
#           ПРИЁМКА ВАЛИДАЦИОННОГО ОТЧЁТА: ЛЁГКИЕ ТЕСТЫ МЕХАНИЗМА
#
# Входит в стандартный runtests: это проверка самого механизма приёмки. Она
# грузит docs/validation/acceptance.jl в Main (как делает Weave), сбрасывает его
# глобальное состояние через acceptance_reset! и работает на tempdir — внешние
# эталоны и артефакты отчёта не трогает.
################################################################################

using Test, CSV, DataFrames

include(joinpath(@__DIR__, "..", "docs", "validation", "acceptance.jl"))

# AccTestSet считает прошедшие, упавшие, ошибочные и broken, а не падает на
# первом же несовпадении, и записывает исход раздела.
@testset "AccTestSet counting" begin
    acceptance_reset!()
    acceptance_run("TST-PASS", "passing block") do
        @test 1 + 1 == 2
        @test 2 + 2 == 4
    end
    acceptance_run("TST-MIX", "mixed block") do
        @test 1 == 1
        @test 1 == 2
        @test error("boom") === nothing
        @test_broken 1 == 2
    end
    rs = filter(r -> r.scenario == "TST-MIX", ACCEPTANCE)
    out = filter(r -> r.kind == "outcome", rs)
    # Итог раздела, плюс по записи на каждый fail и error.
    @test length(out) == 3
    main = filter(r -> startswith(r.what, "mixed block:"), out)
    @test length(main) == 1
    @test main[1].what == "mixed block: 1 passed, 1 failed, 1 errored, 1 broken"
    @test main[1].status == "FAIL"
    @test count(r -> startswith(r.what, "failed: "), out) == 2
    pass = filter(r -> r.scenario == "TST-PASS", ACCEPTANCE)
    @test filter(r -> r.kind == "outcome", pass)[1].status == "PASS"
end

@testset "acceptance_record" begin
    acceptance_reset!()
    @test acceptance_record("TST-REC", "quantity", "v", 1.0, 1.0 + 1e-7) == "PASS"
    @test acceptance_record("TST-REC", "quantity", "v", 1.0, 2.0) == "FAIL"
    rs = acc_rows("TST-REC")
    @test length(rs) == 2
    @test rs[1].difference <= rs[1].limit
    @test rs[2].status == "FAIL"
end

# Внешний вердикт по файлам: журнал обязан существовать и быть непустым.
@testset "verdict journal handling" begin
    acceptance_reset!()
    dir = mktempdir()
    acc = joinpath(dir, "validation_acceptance.tsv")
    CSV.write(acc, DataFrame(scenario = ["API-JOURNAL"], status = ["PASS"]);
              delim = '\t')
    missing_log = joinpath(dir, "no-such-testlog.csv")
    ok, txt = acceptance_verdict_from_files(; acc, log = missing_log)
    @test !ok
    @test occursin("no-such-testlog.csv", txt)
    for jdf in (DataFrame(section = String[], description = String[], key = String[],
                          expected = String[], actual = String[], atol = String[],
                          origin = String[], source = String[], func = String[],
                          expr = String[], status = String[], file = String[],
                          line = String[]),
                DataFrame(status = "pass")) # пустой журнал: 0 записей
        log = joinpath(dir, "testlog.csv")
        CSV.write(log, jdf)
        ok, _ = acceptance_verdict_from_files(; acc, log)
        @test !ok
    end
end

# Обязательный раздел без записей роняет вердикт и называется поимённо.
@testset "verdict missing scenario" begin
    acceptance_reset!()
    dir = mktempdir()
    acc = joinpath(dir, "validation_acceptance.tsv")
    log = joinpath(dir, "testlog.csv")
    CSV.write(log, DataFrame(status = ["pass"],
                             section = ["s"], description = ["d"], key = ["k"],
                             expected = ["e"], actual = ["a"], atol = ["t"],
                             origin = ["o"], source = ["src"], func = ["f"],
                             expr = ["x"], file = ["fl"], line = ["1"]))
    CSV.write(acc, DataFrame(scenario = ["API-JOURNAL"], status = ["PASS"]);
              delim = '\t')
    ok, txt = acceptance_verdict_from_files(; acc, log)
    @test !ok
    @test occursin("PKG-TEST", txt)
end

# Вложенные наборы: AccTestSet обязан сосчитать ровно то, что стандартный Test.
# Эталонные числа (11 pass / 4 fail / 3 error / 2 broken) получены отдельным
# прогоном этого же блока под обычным DefaultTestSet: структура воспроизводит
# категории отчёта — include внутри acceptance_run, вложенные `@testset`,
# явный Test.DefaultTestSet, циклический `@testset for` и ошибка вне `@test`.
# Alias DT нужен Julia 1.10: её парсер принимает тип только standalone symbol.
@testset "AccTestSet equals standard Test accounting" begin
    acceptance_reset!()
    dir = mktempdir()
    open(joinpath(dir, "synthetic_block.jl"); write = true) do io
        write(io, """
        const DT = Test.DefaultTestSet
        @test 1 == 1
        @testset "inner" begin
            @test 1 == 1
            @test 1 == 2
            @test error("x") === nothing
            @test_broken 1 == 2
            @testset "deeper" begin
                @test 1 == 1
                @testset DT "explicit-default" begin
                    @test 1 == 1
                    @test 1 == 2
                end
            end
        end
        @testset DT "top-default" begin
            @test 1 == 1
            @test error("y") === nothing
            @testset "nested-in-default" begin
                @test 1 == 1
                @test_broken 1 == 2
            end
        end
        @testset "looped" for i in 1:3
            @test i > 0
            @test i == 2
        end
        @testset "aborted" begin
            @test 1 == 1
            error("nontest")
        end
        """)
    end
    acceptance_run("SYN", "synthetic") do
        include(joinpath(dir, "synthetic_block.jl"))
    end
    rs = filter(r -> r.scenario == "SYN", ACCEPTANCE)
    main = filter(r -> startswith(r.what, "synthetic:"), rs)
    @test length(main) == 1
    # Эталон стандартного Test: REF 11 pass, 4 fail, 3 error, 2 broken.
    # Двойной учёт завысил бы pass, потеря — занизила бы; проверяется точное
    # равенство всех четырёх счётчиков.
    @test main[1].what ==
          "synthetic: 11 passed, 4 failed, 3 errored, 2 broken"
    @test main[1].status == "FAIL"
    # По записи «failed:» на каждый fail и error, без потерь и дублей.
    @test count(r -> startswith(r.what, "failed: "), rs) == 7
end

# Round-trip: acceptance_write_journal пишет TSV, внешний вердикт по ним тот же.
@testset "verdict round-trip" begin
    acceptance_reset!()
    dir = mktempdir()
    log = joinpath(dir, "testlog.csv")
    CSV.write(log, DataFrame(status = ["pass", "pass"],
                             section = ["s", "s"], description = ["d", "d"],
                             key = ["k", "k"], expected = ["e", "e"],
                             actual = ["a", "a"], atol = ["t", "t"],
                             origin = ["o", "o"], source = ["src", "src"],
                             func = ["f", "f"], expr = ["x", "x"],
                             file = ["fl", "fl"], line = ["1", "2"]))
    for s in ACC_REQUIRED
        acceptance_mark(s, true, "reported")
    end
    # Пишем TSV в tempdir вручную: OUTDIR — константа модуля, менять её в тесте
    # нельзя, а acceptance_write_journal пишет в OUTDIR отчёта.
    accf = joinpath(dir, "validation_acceptance.tsv")
    CSV.write(accf, DataFrame(scenario = [r.scenario for r in ACCEPTANCE],
                              kind = [r.kind for r in ACCEPTANCE],
                              status = [r.status for r in ACCEPTANCE]);
              delim = '\t')
    ok, txt = acceptance_verdict_from_files(; acc = accf, log)
    @test ok
    @test occursin("VERDICT: ACCEPTED", txt)
    acceptance_reset!()
    @test isempty(ACCEPTANCE)
end
