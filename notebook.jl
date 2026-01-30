### A Pluto.jl notebook ###
# v0.20.21

using Markdown
using InteractiveUtils

# ╔═╡ 6d3dc0a0-fdef-11f0-9b99-850ed3db80af
begin
	using Pkg
	Pkg.activate(".")

	using Statistics, Random
	using Lux, Optimisers, Zygote
	using Distributions
	using NNlib: logsumexp
	using Plots

	rng = MersenneTwister(67) # bussin
end

# ╔═╡ 5afc102c-9666-4c68-b134-4eba8a37c359
md"# Simulation-Based Inference in Julia (Lux): Projectile Throw (NPE)

**Goal:** learn an amortized posterior $q_\phi(\theta \mid x)$ where  
- parameters $\theta = (v, \alpha)$ (initial speed + launch angle)  
- observations $x = (R, T)$ (range + flight time) with noise

We train on simulated pairs $(\theta, x)$ and then infer $\theta$ for a new $x_{\text{obs}}$.
"

# ╔═╡ 72121449-d81a-472c-8a79-23fd027dfd6d
md" 
## Simulator

No air resistance.
For $v$ and $\alpha$,
$R=\frac{v^2\sin(2\alpha)}{g}, \qquad T=\frac{2v\sin(\alpha)}{g}$ \
We observe $x=(R,T)$ with Gaussian noise.
"

# ╔═╡ 1f2b61fa-e7e4-4af5-a176-acb1a2122f6d
begin
	const g = 9.81
	deg2rad(a) = a * π / 180

	# Prior over parameters θ = (v, α)
	prior_v = Uniform(5.0, 40.0)     # m/s (if zach is throwing lower top speed)
	prior_α = Uniform(5.0, 85.0)     # degrees

	# Observation noise (tweak for nicer posteriors)
	const σR = 1.0    # meters
	const σT = 0.05   # seconds

	function simulate_x(v, α; rng=rng, σR=σR, σT=σT)
		αr = deg2rad(α)
		R = (v^2 * sin(2αr)) / g
		T = (2v * sin(αr)) / g
		R̃ = R + randn(rng) * σR
		T̃ = T + randn(rng) * σT
		return (R̃, T̃)
	end

	rand_theta(rng=rng) = (v = rand(rng, prior_v),
	                      α = rand(rng, prior_α))
end

# ╔═╡ f446b94a-0bf7-42ca-b9ad-9c5a6cda48f5
md"
## Training data: prior predictive simulations

We generate $(\theta_i, x_i)$ pairs from the prior and simulator.
"

# ╔═╡ d1f61b52-215d-45b9-b5e0-427e83311652
begin
	function make_dataset(N; rng=rng)
		X = zeros(Float32, 2, N)   # observations (R, T)
		Θ = zeros(Float32, 2, N)   # parameters  (v, α)
		for i in 1:N
			θ = rand_theta(rng)
			x = simulate_x(θ.v, θ.α; rng=rng)
			X[:, i] .= Float32.(x)
			Θ[:, i] .= Float32.((θ.v, θ.α))
		end
		return X, Θ
	end

	Ntrain = 50_000
	X, Θ = make_dataset(Ntrain; rng=rng)
end


# ╔═╡ 86324e97-bae4-4263-8ff7-424246322f06
begin
	scatter(X[1, 1:3000], X[2, 1:3000], ms=2, alpha=0.4,
		xlabel="Range R (m)", ylabel="Time T (s)", title="Prior predictive cloud")
end


# ╔═╡ 79ca8d2d-5ca8-448f-8a1f-21fd669e5051
md"
## Normalization

Training is much more stable if we standardize:
- features $x$: subtract mean and divide by std
- parameters $\theta$: same

We train on normalized spaces and unnormalize samples at the end.
"

# ╔═╡ 4a573466-fa91-470f-9e48-48836bd7a01a
begin
	struct Standardizer
		μ::Vector{Float32}
		σ::Vector{Float32}
	end

	function fit_standardizer(A::AbstractMatrix{<:Real})
		μ = Float32.(vec(mean(A; dims=2)))
		σ = Float32.(vec(std(A; dims=2) .+ 1f-6))
		return Standardizer(μ, σ)
	end

	transform(s::Standardizer, A::AbstractMatrix) = (A .- s.μ) ./ s.σ
	invtransform(s::Standardizer, A::AbstractMatrix) = A .* s.σ .+ s.μ
end


# ╔═╡ 137c44c7-e442-4f13-85c6-c2f1c51425b6
begin
	xs = fit_standardizer(X)
	θs = fit_standardizer(Θ)

	Xn = transform(xs, X)
	Θn = transform(θs, Θ)
end

# ╔═╡ c26ded38-0254-4009-abdf-62d27cf991e8
md"
## NPE model: $q_\phi(\theta \mid x)$

We use a Mixture Density Network (MDN):
$q_\phi(\theta\mid x)=\sum_{k=1}^K \pi_k(x)\,\mathcal N(\theta;\mu_k(x), \mathrm{diag}(\sigma_k^2(x)))$

This can represent multimodal / curved posteriors.
"

# ╔═╡ 0bc04cd7-e139-4b88-b1ea-5e7d07ed7aa6
begin
	K = 5                 # mixture components
	D = 2                 # θ dimension: (v, α) in normalized space

	function softmax(v::AbstractVector)
		m = maximum(v)
		ev = exp.(v .- m)
		return ev ./ sum(ev)
	end

	function mdn_unpack(y::AbstractMatrix, K::Int, D::Int)
		# y: (K + 2*K*D) x B
		B = size(y, 2)
		idx = 1
		logits = y[idx:idx+K-1, :]; idx += K
		μ = reshape(y[idx:idx+K*D-1, :], (D, K, B)); idx += K*D
		logσ = reshape(y[idx:idx+K*D-1, :], (D, K, B))
		return logits, μ, logσ
	end

	function mdn_logpdf(θ::AbstractMatrix, logits::AbstractMatrix, μ, logσ)
	    # θ: D×B
	    D, B = size(θ)
	    K = size(logits, 1)
	
	    # log mixture weights: logπ = logsoftmax(logits)
	    maxlog = maximum(logits; dims=1)
	    lse = maxlog .+ log.(sum(exp.(logits .- maxlog); dims=1))
	    logπ = logits .- lse                       # K×B
	
	    c = -0.5f0 * Float32(log(2π))        # scalar
	
	    # component log-likelihoods for each k: returns a K×B matrix, built without mutation
	    comp = map(1:K) do k
	        # Each term is D×B
	        z = (θ .- μ[:, k, :]) ./ exp.(logσ[:, k, :])
	        # Sum over D -> 1×B, then vec -> B
	        vec(sum(c .- logσ[:, k, :] .- 0.5f0 .* z.^2; dims=1))
	    end
	
	    comp_mat = reduce(vcat, (reshape(ck, 1, B) for ck in comp))  # K×B
	
	    # log p = logsumexp_k (logπ_k + comp_k)
	    return vec(logsumexp(logπ .+ comp_mat; dims=1))
	end
end


# ╔═╡ d9be1691-19fe-44e1-a73e-28743e11dac3
md"
## Lux network

An MLP maps normalized observations \(x\) to MDN parameters:
- logits for mixture weights
- component means
- component log-scales
"

# ╔═╡ 13c8a232-705f-448c-a980-cb2fac9e114a
begin
	hidden = 64
	outdim = K + 2*K*D  # logits + means + logσ

	model = Chain(
		Dense(2 => hidden, tanh),
		Dense(hidden => hidden, tanh),
		Dense(hidden => outdim)
	)

	ps, st = Lux.setup(rng, model)
	opt = Optimisers.setup(Optimisers.Adam(1e-3), ps)
end


# ╔═╡ 587d1e93-e712-4fc0-a209-c1343e00fb91
md"
## Training

We maximize $\log q_\phi(\theta\mid x)$ on simulated pairs (equivalently minimize NLL).
"

# ╔═╡ 851a0155-d912-4702-91e8-66ba015b4b57
begin
	function loss_only(ps, st, Xb, Θb)
	    y, _ = Lux.apply(model, Xb, ps, st)
	    logits, μ, logσ = mdn_unpack(y, K, D)
	    ll = mdn_logpdf(Θb, logits, μ, logσ)
	    return -mean(ll)
	end

	function train!(ps, st, opt; Xn=Xn, Θn=Θn, steps=2000, batch=512, rng=rng, log_every=50)
		N = size(Xn, 2)
		loss_hist = Float32[]
		step_hist = Int[]

		for t in 1:steps
		    idx = rand(rng, 1:N, batch)
		    Xb = Xn[:, idx]
		    Θb = Θn[:, idx]

		    # update Lux state (e.g., BatchNorm) without gradients
		    _, st = Lux.apply(model, Xb, ps, st)

		    # compute loss (scalar) for logging and for gradients
		    L = loss_only(ps, st, Xb, Θb)

		    # gradients wrt ps only
		    gs = Zygote.gradient(ps -> loss_only(ps, st, Xb, Θb), ps)[1]
		    opt, ps = Optimisers.update(opt, ps, gs)

		    if t % log_every == 0
		        push!(loss_hist, Float32(L))
		        push!(step_hist, t)
		    end
		end

		return ps, st, step_hist, loss_hist
	end

	pss, sts, step_hist, loss_hist = train!(ps, st, opt; steps=4000, batch=512, rng=rng, log_every=50)
end


# ╔═╡ 70dba3a6-1d43-4a6e-ab37-15fc97dab14f
begin
	plot(loss_hist, xlabel="(every 50 steps)", ylabel="NLL", title="Training curve")
end

# ╔═╡ f3289254-8323-439b-bc24-2c3d02b6804f
md"""
## Posterior for one observation

We generate a synthetic "observed" dataset from a known $\theta^*$, then infer $q_\phi(\theta\mid x_{\text{obs}})$ and compare.
"""

# ╔═╡ de4a8d36-5937-484f-9c13-9000a0bdacb9
begin
	function sample_posterior(x_obs::AbstractVector{<:Real}, ps, st; nsamps=2000, rng=rng)
		# normalize observation
		xn = transform(xs, reshape(Float32.(x_obs), (2,1)))
		y, _ = Lux.apply(model, xn, ps, st)
		logits, μ, logσ = mdn_unpack(y, K, D)

		π = softmax(vec(logits[:, 1]))
		cat = Categorical(π)

		Θs_n = zeros(Float32, D, nsamps)
		for i in 1:nsamps
			k = rand(rng, cat)
			m = μ[:, k, 1]
			s = exp.(logσ[:, k, 1])
			Θs_n[:, i] .= m .+ s .* randn(rng, Float32, D)
		end

		# unnormalize θ samples back to physical units (v, α)
		return invtransform(θs, Θs_n)
	end

	# Create a synthetic observed dataset
	θ_true = (v = 22.0, α = 40.0)
	x_obs = collect(simulate_x(θ_true.v, θ_true.α; rng=rng))

	Θpost = sample_posterior(x_obs, ps, st; nsamps=4000, rng=rng)
end


# ╔═╡ 249a0476-d5b0-45f6-ae2f-1b7ed4c26d9b
begin
	scatter(Θpost[1, 1:2000], Θpost[2, 1:2000], ms=2, alpha=0.35,
		xlabel="v (m/s)", ylabel="α (deg)", title="Posterior samples q(θ|x_obs)")
	scatter!([θ_true.v], [θ_true.α], ms=6, label="true θ")
end


# ╔═╡ bf9fc158-1721-439d-bf3a-b4493826a1b1
md"
## Posterior predictive check (PPC)

Sample $\theta^{(m)} \sim q_\phi(\theta\mid x_{\text{obs}})$, simulate $x^{(m)}$, and compare to $x_{\text{obs}}$.
"

# ╔═╡ 7c626ef5-f3bb-4e80-9e58-6ad9d4624a3d
begin
	function posterior_predictive(Θs; rng=rng)
		M = size(Θs, 2)
		Xsim = zeros(Float32, 2, M)
		for i in 1:M
			v, α = Θs[1, i], Θs[2, i]
			R̃, T̃ = simulate_x(v, α; rng=rng)
			Xsim[:, i] .= Float32.((R̃, T̃))
		end
		return Xsim
	end

	Xpp = posterior_predictive(Θpost[:, 1:2000]; rng=rng)
end


# ╔═╡ 7533777d-a69d-4648-8172-50bbda04f335
begin
	p1 = histogram(Xpp[1, :], bins=40, xlabel="R (m)", title="PPC: Range", alpha=0.6, label="sim")
	vline!([x_obs[1]], label="obs")

	p2 = histogram(Xpp[2, :], bins=40, xlabel="T (s)", title="PPC: Time", alpha=0.6, label="sim")
	vline!([x_obs[2]], label="obs")

	plot(p1, p2, layout=(1,2))
end


# ╔═╡ 27d27b5b-c306-42d1-af08-fde9d2ca491d
md"""
## Simulation-Based Calibration (SBC)

Repeat:
1. sample $\theta \sim p(\theta)$
2. sample $x \sim p(x\mid\theta)$
3. infer posterior samples and record rank of true $\theta$ among samples

If calibrated, ranks are (approximately) uniform.
"""

# ╔═╡ f0a6bea3-0f51-4de2-ad71-15cc0a1a0faa
begin
	function sbc(ps, st; reps=1000, nsamps=500, rng=rng)
		ranks_v = Int[]
		ranks_α = Int[]
		for r in 1:reps
			θ = rand_theta(rng)
			x = collect(simulate_x(θ.v, θ.α; rng=rng))
			Θs = sample_posterior(x, ps, st; nsamps=nsamps, rng=rng)

			# rank = how many posterior samples are <= true value
			push!(ranks_v, count(<=(θ.v), vec(Θs[1, :])) + 1)
			push!(ranks_α, count(<=(θ.α), vec(Θs[2, :])) + 1)
		end
		return ranks_v, ranks_α
	end

	rv, rα = sbc(ps, st; reps=100, nsamps=500, rng=rng)
end


# ╔═╡ 18fe9ab1-1576-4a66-89ad-ceb53dcbc2cd
begin
	p3 = histogram(rv, bins=20, xlabel="rank(v)", title="SBC rank: v", label="")
	p4 = histogram(rα, bins=20, xlabel="rank(α)", title="SBC rank: α", label="")
	plot(p3, p4, layout=(1,2), size=(900,350))
end


# ╔═╡ Cell order:
# ╠═6d3dc0a0-fdef-11f0-9b99-850ed3db80af
# ╟─5afc102c-9666-4c68-b134-4eba8a37c359
# ╠═72121449-d81a-472c-8a79-23fd027dfd6d
# ╠═1f2b61fa-e7e4-4af5-a176-acb1a2122f6d
# ╟─f446b94a-0bf7-42ca-b9ad-9c5a6cda48f5
# ╠═d1f61b52-215d-45b9-b5e0-427e83311652
# ╠═86324e97-bae4-4263-8ff7-424246322f06
# ╟─79ca8d2d-5ca8-448f-8a1f-21fd669e5051
# ╠═4a573466-fa91-470f-9e48-48836bd7a01a
# ╠═137c44c7-e442-4f13-85c6-c2f1c51425b6
# ╟─c26ded38-0254-4009-abdf-62d27cf991e8
# ╠═0bc04cd7-e139-4b88-b1ea-5e7d07ed7aa6
# ╟─d9be1691-19fe-44e1-a73e-28743e11dac3
# ╠═13c8a232-705f-448c-a980-cb2fac9e114a
# ╟─587d1e93-e712-4fc0-a209-c1343e00fb91
# ╠═851a0155-d912-4702-91e8-66ba015b4b57
# ╟─70dba3a6-1d43-4a6e-ab37-15fc97dab14f
# ╟─f3289254-8323-439b-bc24-2c3d02b6804f
# ╠═de4a8d36-5937-484f-9c13-9000a0bdacb9
# ╟─249a0476-d5b0-45f6-ae2f-1b7ed4c26d9b
# ╟─bf9fc158-1721-439d-bf3a-b4493826a1b1
# ╠═7c626ef5-f3bb-4e80-9e58-6ad9d4624a3d
# ╟─7533777d-a69d-4648-8172-50bbda04f335
# ╟─27d27b5b-c306-42d1-af08-fde9d2ca491d
# ╟─f0a6bea3-0f51-4de2-ad71-15cc0a1a0faa
# ╟─18fe9ab1-1576-4a66-89ad-ceb53dcbc2cd
