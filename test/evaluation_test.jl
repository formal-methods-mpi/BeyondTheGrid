@isdefined(ttest_config) || include("test_helpers.jl")

@testset "error_metrics: the error statistics of one fit" begin
    diff = [1.0, -2.0, 0.5]
    m = error_metrics(SurrogateEvaluation(diff, 2.0, nothing, true, nothing, nothing, NaN, nothing))
    @test keys(m) == (:MSE, :RMSE, :NRMSE, :MaxAbsError, :MeanDiff, :MAE, :SDError)
    @test m.MSE ≈ (1.0 + 4.0 + 0.25) / 3
    @test m.RMSE ≈ sqrt(m.MSE)
    @test m.NRMSE ≈ m.RMSE / 2.0
    @test m.MaxAbsError == 2.0
    @test m.MAE ≈ 3.5 / 3
    @test m.MeanDiff ≈ -0.5 / 3
    @test m.SDError ≈ std(diff)
end

@testset "error_metrics: the calibration statistics of a fit with a predictive SD" begin
    diff = [1.0, -2.0, 0.5]
    m = error_metrics(SurrogateEvaluation(diff, 2.0, [1.0, 1.0, 1.0], true, nothing, nothing, NaN, nothing))
    @test keys(m)[end-2:end] == (:Coverage95, :MeanZ2, :NLPD)
    @test m.Coverage95 ≈ 2 / 3          # |-2| lies outside ±1.96
    @test m.MeanZ2 ≈ (1.0 + 4.0 + 0.25) / 3
    @test m.NLPD ≈ log(2π) / 2 + m.MeanZ2 / 2
end

@testset "pointwise_errors lays the errors out next to the test points" begin
    td = small_training_data()
    diff = collect(range(-0.1, 0.1; length=length(td.X)))
    df = pointwise_errors(evaluation_with_diff(diff), td)
    @test names(df) == ["x1", "x2", "x3", "estimated", "analytical", "diff"]
    @test Matrix(df[:, ["x1", "x2", "x3"]]) == SimulationStrategies.inputs_to_matrix(td.X)
    @test df.analytical == outcome.(td.Y)
    @test df.estimated ≈ outcome.(td.Y) .+ diff
    @test df.diff == diff
    @test_throws ArgumentError pointwise_errors(evaluation_with_diff(diff[1:2]), td)
    sd = fill(0.2, length(td.X))
    @test pointwise_errors(SurrogateEvaluation(diff, 1.0, sd, true, nothing, nothing, NaN, nothing), td).pred_sd == sd
end
