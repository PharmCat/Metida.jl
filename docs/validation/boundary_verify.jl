function bv_gate!(gates, candidate, name, passed, observed, threshold, n; complete = true)
    status = !complete ? "INCOMPLETE" : (passed ? "PASS" : "FAIL")
    push!(gates, (candidate = candidate, gate = name, status = status,
        observed = observed, threshold = threshold, n = n))
end

function bv_metrics(df)
    p = Float64.(df.pvalue)
    p = p[isfinite.(p)]
    covered = Float64.(df.covered)
    covered = covered[isfinite.(covered)]
    r05 = count(<(0.05), p)
    r01 = count(<(0.01), p)
    return (n = nrow(df), available = length(p), availability = length(p) / max(nrow(df), 1),
        upper05 = ci_wilson(r05, length(p); side = :upper),
        upper01 = ci_wilson(r01, length(p); side = :upper),
        coverage = isempty(covered) ? NaN : ci_mean(covered),
        coverage_lower = ci_wilson(count(==(1.0), covered), length(covered); side = :lower))
end

function bv_paired_upper(raw, candidate, baseline, scenario, contrast, alpha, lookup = nothing)
    if lookup === nothing
        a = filter(r -> r.candidate == candidate && r.scenario == scenario &&
            r.contrast == contrast && !r.boundary, raw)
        b = filter(r -> r.candidate == baseline && r.scenario == scenario &&
            r.contrast == contrast && !r.boundary, raw)
    else
        a = lookup[(candidate, scenario, contrast, false)]
        b = lookup[(baseline, scenario, contrast, false)]
    end
    joined = innerjoin(select(a, :replicate, :pvalue => :pa),
        select(b, :replicate, :pvalue => :pb), on = :replicate)
    valid = isfinite.(joined.pa) .& isfinite.(joined.pb)
    joined = joined[valid, :]
    isempty(joined) && return NaN, 0
    d = Float64.(joined.pa .< alpha) .- Float64.(joined.pb .< alpha)
    return ci_mean(d) + quantile(Normal(), 0.95) * ci_sd(d) / sqrt(length(d)), length(d)
end

function bv_enriched(pilot_raw)
    baseline = pilot_raw.candidate[1] == "OIM" ? "OIM" : "PBtest"
    rows = filter(r -> r.candidate == baseline && r.contrast == "sequence" && r.primary,
        pilot_raw)
    grouped = combine(groupby(rows, :scenario),
        :boundary => (x -> ci_mean(Float64.(x))) => :boundary_rate)
    return filter(:boundary_rate => >=(0.05), grouped)
end

function bv_decision(gates, candidate)
    statuses = [g.status for g in gates if g.candidate == candidate]
    "INCOMPLETE" in statuses && return "INCOMPLETE"
    "FAIL" in statuses && return "REJECTED"
    return isempty(statuses) ? "INCOMPLETE" : "ACCEPTED"
end

function bv_decision_selftest()
    @testset "Boundary verdict completeness has priority" begin
        gates = [(candidate = "X", gate = "numeric", status = "FAIL", observed = 1,
            threshold = 0, n = 1),
            (candidate = "X", gate = "integrity", status = "INCOMPLETE", observed = 0,
                threshold = 1, n = 0)]
        @test bv_decision(gates, "X") == "INCOMPLETE"
        @test bv_decision(gates[1:1], "X") == "REJECTED"
        @test bv_decision(NamedTuple[], "X") == "INCOMPLETE"
    end
end

function bv_integrity(method, confirm_dir, pilot_dir, raw, pilot, scenarios, reps, candidates,
        gate_candidates; nsim = 0, run_tag = "", reps_primary = 10_000, reps_secondary = 2_000)
    expected_enriched = bv_enriched(pilot)
    pilot_enriched = joinpath(pilot_dir, "boundary_enriched.csv")
    frozen_path = joinpath(confirm_dir, "boundary_enriched_frozen.csv")
    issues = String[]
    enriched = Set(expected_enriched.scenario)
    if isfile(frozen_path)
        frozen = CSV.read(frozen_path, DataFrame)
        enriched = Set(frozen.scenario)
        Set(frozen.scenario) == Set(expected_enriched.scenario) ||
            push!(issues, "frozen boundary-enriched scenarios differ from pilot")
    else
        push!(issues, "missing frozen boundary-enriched scenarios")
    end
    append!(issues, si_enriched_issues(enriched, getproperty.(scenarios, :name)))
    config = bi_run_config(method, "confirm", reps_primary, reps_secondary; candidates, scenarios,
        run_tag, nsim, enriched_path = pilot_enriched)
    append!(issues, si_metadata_issues(joinpath(confirm_dir, "metadata.csv"), config))
    indices = Dict(s.name => i for (i, s) in enumerate(bi_scenarios()))
    append!(issues, si_raw_integrity(raw, getproperty.(scenarios, :name), reps,
        candidates, CI_CONTRASTS, "confirm", indices, bi_seed))
    gates = NamedTuple[]
    for candidate in gate_candidates, issue in issues
        bv_gate!(gates, candidate, "integrity/$(length(gates) + 1)", false, issue,
            "valid evidence", 0; complete = false)
    end
    return enriched, gates, isempty(issues)
end

function bv_incomplete_decision(confirm_dir, candidates, reason)
    mkpath(confirm_dir)
    gates = DataFrame(candidate = candidates, gate = fill("integrity/files", length(candidates)),
        status = fill("INCOMPLETE", length(candidates)), observed = fill(reason, length(candidates)),
        threshold = fill("complete evidence", length(candidates)), n = zeros(Int, length(candidates)))
    decisions = DataFrame(candidate = candidates, decision = fill("INCOMPLETE", length(candidates)))
    CSV.write(joinpath(confirm_dir, "verification_gates.csv"), gates)
    CSV.write(joinpath(confirm_dir, "decision.csv"), decisions)
    println(decisions)
    return decisions
end

function bv_verify_analytic()
    pilot_dir = joinpath(BI_ROOT, "analytic", "pilot")
    confirm_dir = joinpath(BI_ROOT, "analytic", "confirm")
    rawpath = joinpath(confirm_dir, "raw.csv")
    pilotpath = joinpath(pilot_dir, "raw.csv")
    gate_candidates = ["EIM", "AI", "CR2"]
    if !isfile(rawpath) || !isfile(pilotpath)
        return bv_incomplete_decision(confirm_dir, gate_candidates,
            "missing analytic raw or pilot CSV")
    end
    raw = CSV.read(rawpath, DataFrame)
    pilot = CSV.read(pilotpath, DataFrame)
    scenarios = bi_scenarios()
    reps = Dict(s.name => (s.primary ? 10_000 : 2_000) for s in scenarios)
    candidates = ["OIM", "EIM", "AI", "CR0", "CR2", "CR3"]
    enriched, gates, complete = bv_integrity("analytic", confirm_dir, pilot_dir, raw, pilot,
        scenarios, reps, candidates, ["EIM", "AI", "CR2"])
    summary = ci_summarize(raw)
    CSV.write(joinpath(confirm_dir, "verification_summary.csv"), summary)
    lookup = Dict{Tuple{String, String, String, Bool}, Any}()
    for (key, group) in pairs(groupby(raw, [:candidate, :scenario, :contrast, :boundary]))
        lookup[(String(key.candidate), String(key.scenario), String(key.contrast),
            Bool(key.boundary))] = group
    end
    for candidate in ["EIM", "AI", "CR2"]
        for scenario in bi_scenarios()
            scenario.name in enriched || continue
            for contrast in CI_CONTRASTS
                rows = filter(r -> r.scenario == scenario.name && r.candidate == candidate &&
                    r.contrast == contrast && r.stratum == "boundary", summary)
                if nrow(rows) != 1
                    bv_gate!(gates, candidate, "$(scenario.name)/$contrast/summary", false,
                        nrow(rows), 1, 0; complete = false)
                    continue
                end
                row = rows[1, :]
                enough = row.n >= 1000
                bv_gate!(gates, candidate, "$(scenario.name)/$contrast/a05",
                    enough && row.upper05 <= 0.06, row.upper05, 0.06, row.n;
                    complete = complete && enough)
                bv_gate!(gates, candidate, "$(scenario.name)/$contrast/a01",
                    enough && row.upper01 <= 0.015, row.upper01, 0.015, row.n;
                    complete = complete && enough)
                bv_gate!(gates, candidate, "$(scenario.name)/$contrast/availability",
                    enough && row.availability >= 0.99, row.availability, 0.99, row.n;
                    complete = complete && enough)
                if contrast != "period"
                    ok = row.coverage_lower >= 0.94 && row.coverage <= 0.97
                    bv_gate!(gates, candidate, "$(scenario.name)/$contrast/coverage",
                        enough && ok, "$(row.coverage_lower)/$(row.coverage)", "0.94/0.97",
                        row.n; complete = complete && enough)
                end
            end
        end
        for contrast in CI_CONTRASTS
            rows = filter(r -> r.scenario in enriched && r.candidate == candidate &&
                r.contrast == contrast && r.boundary, raw)
            m = bv_metrics(rows)
            bv_gate!(gates, candidate, "pooled/$contrast/a05", m.upper05 <= 0.06,
                m.upper05, 0.06, m.n; complete = complete)
            bv_gate!(gates, candidate, "pooled/$contrast/a01", m.upper01 <= 0.015,
                m.upper01, 0.015, m.n; complete = complete)
            if candidate in ("EIM", "AI")
                for scenario in bi_scenarios(), (alpha, tol) in [(0.05, 0.005), (0.01, 0.002)]
                    upper, n = bv_paired_upper(raw, candidate, "OIM", scenario.name, contrast, alpha,
                        lookup)
                    bv_gate!(gates, candidate, "$(scenario.name)/$contrast/paired-$alpha",
                        isfinite(upper) && upper <= tol, upper, tol, n; complete = complete)
                end
            end
        end
    end
    gate_df = DataFrame(gates)
    CSV.write(joinpath(confirm_dir, "verification_gates.csv"), gate_df)
    decisions = DataFrame(candidate = ["EIM", "AI", "CR2"],
        decision = [bv_decision(gates, c) for c in ["EIM", "AI", "CR2"]])
    CSV.write(joinpath(confirm_dir, "decision.csv"), decisions)
    println(decisions)
    return decisions
end

function bv_verify_bootstrap()
    pilot_dir = joinpath(BI_ROOT, "bootstrap", "pilot_B199")
    confirm_dir = joinpath(BI_ROOT, "bootstrap", "confirm_B999")
    rawpath = joinpath(confirm_dir, "raw.csv")
    pilotpath = joinpath(pilot_dir, "raw.csv")
    if !isfile(rawpath) || !isfile(pilotpath)
        return bv_incomplete_decision(confirm_dir, ["PBtest", "PB-F"],
            "missing bootstrap raw or pilot CSV")
    end
    raw = CSV.read(rawpath, DataFrame)
    pilot = CSV.read(pilotpath, DataFrame)
    scenarios = filter(s -> s.name in BI_BOOTSTRAP_SCENARIOS, bi_scenarios())
    reps = Dict(s.name => 2_000 for s in scenarios)
    candidates = ["PBtest", "PB-F"]
    nsims = unique(raw.nsim)
    nsim = length(nsims) == 1 ? Int(first(nsims)) : 0
    run_tag = "_B$nsim"
    enriched, gates, complete = bv_integrity("bootstrap", confirm_dir, pilot_dir, raw, pilot,
        scenarios, reps, candidates, candidates; nsim, run_tag,
        reps_primary = 2_000, reps_secondary = 2_000)
    length(nsims) == 1 || push!(gates, (candidate = "PBtest", gate = "integrity/nsim",
        status = "INCOMPLETE", observed = join(nsims, ";"), threshold = "one nsim", n = 0))
    complete &= length(nsims) == 1
    summary = ci_summarize(raw)
    for candidate in ["PBtest", "PB-F"]
        for name in BI_BOOTSTRAP_SCENARIOS
            fitrows = filter(r -> r.scenario == name && r.candidate == candidate &&
                r.contrast == "sequence", raw)
            failure_rate = sum(fitrows.inner_fail .+ fitrows.negative_lrt) /
                sum(fitrows.nsim)
            bv_gate!(gates, candidate, "$name/inner-failures", failure_rate <= 0.01,
                failure_rate, 0.01, nrow(fitrows); complete = complete)
            name in enriched || continue
            for contrast in CI_CONTRASTS
                rows = filter(r -> r.scenario == name && r.candidate == candidate &&
                    r.contrast == contrast && r.stratum == "boundary", summary)
                if nrow(rows) != 1
                    bv_gate!(gates, candidate, "$name/$contrast/summary", false,
                        nrow(rows), 1, 0; complete = false)
                    continue
                end
                row = rows[1, :]
                enough = row.n >= 1000
                bv_gate!(gates, candidate, "$name/$contrast/a05",
                    enough && row.upper05 <= 0.06, row.upper05, 0.06, row.n;
                    complete = complete && enough)
                bv_gate!(gates, candidate, "$name/$contrast/a01",
                    enough && row.upper01 <= 0.015, row.upper01, 0.015, row.n;
                    complete = complete && enough)
                bv_gate!(gates, candidate, "$name/$contrast/availability",
                    enough && row.availability >= 0.99, row.availability, 0.99, row.n;
                    complete = complete && enough)
            end
        end
        sensitivity_path = joinpath(BI_ROOT, "bootstrap", "confirm_B1999", "raw.csv")
        if !isfile(sensitivity_path)
            bv_gate!(gates, candidate, "B1999-sensitivity", false, "missing", "present", 0;
                complete = false)
        else
            sensitivity = CSV.read(sensitivity_path, DataFrame)
            for name in ["primary_n12_r1p0", "primary_n24_r0p8"], contrast in CI_CONTRASTS
                base = filter(r -> r.scenario == name && r.candidate == candidate &&
                    r.contrast == contrast, raw)
                sens = filter(r -> r.scenario == name && r.candidate == candidate &&
                    r.contrast == contrast, sensitivity)
                joined = innerjoin(select(base, :replicate, :pvalue => :p999),
                    select(sens, :replicate, :pvalue => :p1999), on = :replicate)
                valid = isfinite.(joined.p999) .& isfinite.(joined.p1999)
                joined = joined[valid, :]
                difference = isempty(joined) ? NaN : abs(ci_mean(Float64.(joined.p999 .< 0.05) .-
                    Float64.(joined.p1999 .< 0.05)))
                enough = nrow(joined) >= 1900
                bv_gate!(gates, candidate, "$name/$contrast/B1999-sensitivity",
                    enough && isfinite(difference) && difference <= 0.005,
                    difference, 0.005, nrow(joined); complete = complete && enough)
            end
        end
    end
    gate_df = DataFrame(gates)
    CSV.write(joinpath(confirm_dir, "verification_gates.csv"), gate_df)
    decisions = DataFrame(candidate = ["PBtest", "PB-F"],
        decision = [bv_decision(gates, c) for c in ["PBtest", "PB-F"]])
    CSV.write(joinpath(confirm_dir, "decision.csv"), decisions)
    println(decisions)
    return decisions
end
