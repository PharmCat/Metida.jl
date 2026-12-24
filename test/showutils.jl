using Metida
using Test

@testset "Text table output without PrettyTables imports" begin
    @test !isdefined(Metida, :PrettyTables)

    strings = ["plain", "β", "σ²", "line\nbreak"]
    floats = [0.0, NaN, Inf, -0.07916666666666666]
    ints = [1, -2, 30, 400]
    comments = Union{Missing, String}["x", missing, "γ", "z"]
    table = Metida.metida_table(strings, floats, ints, comments;
        names = (:Name, :β, :N, :Comment))
    expected_lines(lines) = join(lines, "\n") * "\n"

    auto_expected = expected_lines([
        raw" ------------- ------------ ------- ---------",
        raw"         Name            β       N   Comment",
        raw"       String      Float64   Int64   String?",
        raw" ------------- ------------ ------- ---------",
        raw"        plain          0.0       1         x",
        raw"            β          NaN      -2   missing",
        raw"           σ²          Inf      30         γ",
        raw"  line\nbreak   -0.0791667     400         z",
        raw" ------------- ------------ ------- ---------",
    ])
    explicit_expected = expected_lines([
        raw" ------------- ------------ ----- ---------",
        raw"         Name            β     N   Comment",
        raw" ------------- ------------ ----- ---------",
        raw"        plain          0.0     1         x",
        raw"            β          NaN    -2   missing",
        raw"           σ²          Inf    30         γ",
        raw"  line\nbreak   -0.0791667   400         z",
        raw" ------------- ------------ ----- ---------",
    ])
    borderless_expected = expected_lines([
        raw"  Random 1    σ² formulation: 1   var   0.200097",
        raw"  Residual    σ²                  var   NaN",
        raw"  Unicode β   missing             var   missing",
    ])

    @test sprint(Metida._show_compact_table, table) == auto_expected
    explicit = sprint(io -> Metida._show_compact_table(io, table; header = names(table)))
    @test explicit == explicit_expected
    matrix = Any[
        "Random 1" "σ² formulation: 1" :var 0.200097
        "Residual" "σ²" :var NaN
        "Unicode β" "missing" :var missing
    ]
    @test sprint(Metida._show_borderless_table, matrix) == borderless_expected

    estimate = Metida.EstimateTable(
        ["Estimate"], [-0.07916666666666666], [0.277378], [5.81897],
        [0.285411], [0.785215], [0.9], [-0.62118], [0.462847],
    )
    estimate_expected = expected_lines([
        raw"  Estiamte",
        raw" ---------- ------------ ---------- --------- ---------- ---------- --------- ---------- ----------",
        raw"      Name     Estimate         SE        DF          t       pval     Level        LCI        UCI",
        raw"    String      Float64    Float64   Float64    Float64    Float64   Float64    Float64    Float64",
        raw" ---------- ------------ ---------- --------- ---------- ---------- --------- ---------- ----------",
        raw"  Estimate   -0.0791667   0.277378   5.81897   0.285411   0.785215       0.9   -0.62118   0.462847",
        raw" ---------- ------------ ---------- --------- ---------- ---------- --------- ---------- ----------",
    ])
    @test sprint(show, estimate) == estimate_expected

    contrast = Metida.ContrastTable(
        ["Contrast"], [0.202728], [3.0], [7.57545], [0.891521],
    )
    contrast_expected = expected_lines([
        raw" ---------- ---------- ----- --------- ----------",
        raw"      Name          F   ndf       ddf       pval",
        raw" ---------- ---------- ----- --------- ----------",
        raw"  Contrast   0.202728   3.0   7.57545   0.891521",
        raw" ---------- ---------- ----- --------- ----------",
    ])
    @test sprint(show, contrast) == contrast_expected

    means = Metida.EstimateTable(
        ["formulation: 1", "formulation: 2"],
        [1.61667, 1.5375],
        [0.212731, 0.178],
        [3.0, 3.0],
        [7.59957, 8.63764],
        [0.00472796, 0.00326376],
        [0.95, 0.95],
        [0.939661, 0.971024],
        [2.29367, 2.10398],
    )
    lsmeans = Metida.LSMeansTable(
        means,
        nothing,
        [:formulation],
        [["1"], ["2"]],
        [10, 10],
        [true, true],
        :equal,
        Dict{Symbol, Float64}(),
    )
    lsmeans_expected = expected_lines([
        raw"  Least-squares means (weights = :equal)",
        raw" ---------------- ---------- ---------- --------- --------- ------------ ---------- --------- -------",
        raw"            Name   Estimate         SE        DF         t         pval        LCI       UCI       N",
        raw"          String    Float64    Float64   Float64   Float64      Float64    Float64   Float64   Int64",
        raw" ---------------- ---------- ---------- --------- --------- ------------ ---------- --------- -------",
        raw"  formulation: 1    1.61667   0.212731       3.0   7.59957   0.00472796   0.939661   2.29367      10",
        raw"  formulation: 2     1.5375      0.178       3.0   8.63764   0.00326376   0.971024   2.10398      10",
        raw" ---------------- ---------- ---------- --------- --------- ------------ ---------- --------- -------",
    ])
    @test sprint(show, lsmeans) == lsmeans_expected

    pairwise = Metida.LSMeansTable(
        means,
        estimate,
        [:formulation],
        [["1"], ["2"]],
        [10, 10],
        [true, true],
        :equal,
        Dict{Symbol, Float64}(),
    )
    pairwise_expected = lsmeans_expected * "\n  Pairwise differences\n" * estimate_expected
    @test sprint(show, pairwise) == pairwise_expected

    empty_table = Metida.metida_table(String[], Float64[]; names = (:Name, :Value))
    empty_expected = expected_lines([
        raw" -------- ---------",
        raw"    Name     Value",
        raw"  String   Float64",
        raw" -------- ---------",
        raw" -------- ---------",
    ])
    @test sprint(Metida._show_compact_table, empty_table) == empty_expected

    union_table = Metida.metida_table(Union{Int, String}[1, "a"]; names = (:Value,))
    union_expected = expected_lines([
        raw" ------------------",
        raw"             Value",
        raw"  U{Int64, String}",
        raw" ------------------",
        raw"                 1",
        raw"                 a",
        raw" ------------------",
    ])
    @test sprint(Metida._show_compact_table, union_table) == union_expected

    io = IOBuffer()
    @test Metida._show_compact_table(io, table) === nothing
    @test Metida._show_borderless_table(io, matrix) === nothing
end
