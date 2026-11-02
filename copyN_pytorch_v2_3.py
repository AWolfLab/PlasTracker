import gc
import os
import time
import numpy as np
import pandas as pd
import torch
from scipy.stats import chi2
from statsmodels.stats.multitest import multipletests


def copyN_pytorch(
    contact_map,
    B=10,
    fdr_alpha=0.05,
    length_threshold=3000,
    target_cp_null=0.05,
    max_epochs=2000,
    boot_epochs=300,
    num_threads=None,
):
    """
    PlasTracker v2.3 — Hard shotgun constraint via reparametrization.
    Changes from v2.1:
      - The optimizer now learns delta_pairs (relative log-cp) rather than
        gamma_pairs (absolute log-cp). On every forward pass, gamma is derived
        from delta via a closed-form reparametrisation that enforces:

            Σ_k  exp(gamma_k * std_a) * a_k  =  plasmid_rpk_p

        exactly for each plasmid p. Derivation:
            Write gamma_k = delta_k + C_p.
            Substituting into the constraint and solving for C_p:
                C_p = [ log(plasmid_rpk_p) - logsumexp(delta_k*std_a + log(a_k)) ] / std_a
            Because logsumexp is differentiable, gradients flow from the
            NegBin NLL through gamma_k back to delta_k, so Hi-C contacts
            still determine the relative distribution across MAGs.

      - Consequence: the absolute magnitude of cp is anchored to shotgun
        depth by construction; no penalty term or lambda hyperparameter is
        needed. For a plasmid with a single candidate MAG, gamma is fully
        determined by the shotgun ratio (delta has no gradient and stays 0).

      - delta_pairs is initialised at 0 (equal cp for all MAGs of a plasmid)
        and the constraint immediately converts this to the shotgun-implied cp.
    """
    total_start_time = time.time()

    # --- 0. CPU Threading Setup ---
    t0 = time.time()
    if num_threads is None:
        num_threads = os.cpu_count() or 4
    try:
        torch.set_num_threads(num_threads)
    except RuntimeError:
        pass
    try:
        torch.set_num_interop_threads(min(4, num_threads))
    except RuntimeError:
        pass
    device = "cpu"
    print(f"[Step 0] Setup CPU threading ({num_threads} threads) | Done in {time.time() - t0:.2f}s")

    # --- 1. Pair Metadata Mapping ---
    t0 = time.time()
    selected_bin_objs = [b for b in contact_map.bins if b.name in contact_map.selected_bins]

    pair_metadata_raw = []
    pair_key_to_id = {}
    for plasmid in contact_map.plasmid_contigs:
        for bin_obj in selected_bin_objs:
            pair_key = f"{plasmid.name}__{bin_obj.name}"
            if pair_key not in pair_key_to_id:
                pair_key_to_id[pair_key] = len(pair_metadata_raw)
                pair_metadata_raw.append({
                    "plasmid_name": plasmid.name,
                    "bin_name": bin_obj.name,
                    "pair_key": pair_key
                })
    print(f"[Step 1] Pair metadata mapping ({len(pair_metadata_raw)} raw candidate pairs) | Done in {time.time() - t0:.2f}s")

    # --- 2. Record Generation ---
    t0 = time.time()
    def generate_records():
        for bin_obj in selected_bin_objs:
            abundance = bin_obj.abundance
            seqs = bin_obj.sequences
            for i, seq1 in enumerate(seqs):
                l1, s1 = seq1.length, seq1.sites
                if l1 < length_threshold:
                    continue
                idx1 = contact_map.ref_seq_idx_map[seq1.name]
                for seq2 in seqs[i+1:]:
                    l2, s2 = seq2.length, seq2.sites
                    if l2 < length_threshold:
                        continue
                    idx2 = contact_map.ref_seq_idx_map[seq2.name]
                    h = contact_map.contact_counter.getitem((idx1, idx2))
                    yield ("host_host", bin_obj.name, l1, s1, l2, s2, abundance, h, -1)

        for plasmid in contact_map.plasmid_contigs:
            l1, s1 = plasmid.length, plasmid.sites
            idx_plasmid = contact_map.ref_seq_idx_map[plasmid.name]
            for bin_obj in selected_bin_objs:
                pair_key = f"{plasmid.name}__{bin_obj.name}"
                p_id = pair_key_to_id[pair_key]
                abun = bin_obj.abundance
                for seq in bin_obj.sequences:
                    l2, s2 = seq.length, seq.sites
                    if l2 < length_threshold:
                        continue
                    idx_seq = contact_map.ref_seq_idx_map[seq.name]
                    h = contact_map.contact_counter.getitem((idx_plasmid, idx_seq))
                    yield ("host_plasmid", bin_obj.name, l1, s1, l2, s2, abun, h, p_id)

    records = list(generate_records())
    if len(records) == 0:
        raise ValueError("No valid sequence pairs met the length threshold criterion.")
    print(f"[Step 2] Record generation ({len(records)} total sequence pairs) | Done in {time.time() - t0:.2f}s")

    # --- 3. Feature Matrix Construction & Filtering ---
    t0 = time.time()
    l1_l2 = np.array([r[2] * r[4] for r in records], dtype=np.float32)
    s1_s2 = np.array([r[3] * r[5] for r in records], dtype=np.float32)
    a_k   = np.array([r[6] for r in records], dtype=np.float32)

    log_l1l2_np = np.log(l1_l2)
    log_s1s2_np = np.log(s1_s2 + 1.0)
    log_ak2_np  = (2.0 * np.log(a_k + 1e-6)).astype(np.float32)

    H_np             = np.array([r[7] for r in records], dtype=np.float32)
    pair_indices_raw = np.array([r[8] for r in records], dtype=np.int64)

    pair_sums = {}
    for pid, h in zip(pair_indices_raw, H_np):
        if pid >= 0:
            pair_sums[pid] = pair_sums.get(pid, 0) + h

    active_pids = {pid for pid, total_h in pair_sums.items() if total_h > 0}

    pair_metadata = []
    pid_remap = {}
    for old_pid, pm in enumerate(pair_metadata_raw):
        if old_pid in active_pids:
            pid_remap[old_pid] = len(pair_metadata)
            pair_metadata.append(pm)

    pair_total_contacts = {
        pid_remap[old_pid]: int(total_h)
        for old_pid, total_h in pair_sums.items()
        if old_pid in pid_remap
    }

    pair_indices_np = np.array([pid_remap.get(pid, -1) for pid in pair_indices_raw], dtype=np.int64)
    num_pairs = len(pair_metadata)
    print(f"[Step 3] Active pairs filtered ({num_pairs} active pairs remaining) | Done in {time.time() - t0:.2f}s")

    # --- 3.5 Constraint Data Structures (v2.3) ---
    # For each active pair: host bin RPK (a_k in the constraint sum).
    # For each unique plasmid: its shotgun RPK and the pair indices it owns.
    # These are used inside compute_gamma_from_delta every forward pass.
    bin_rpk_map    = {b.name: float(b.abundance) for b in selected_bin_objs}
    plasmid_rpk_map = {p.name: float(p.abundance) for p in contact_map.plasmid_contigs}

    pair_bin_rpk_np = np.array(
        [bin_rpk_map[pm["bin_name"]] for pm in pair_metadata], dtype=np.float32
    )
    pair_bin_rpk_tensor = torch.tensor(pair_bin_rpk_np, dtype=torch.float32, device=device)

    plasmid_to_active_pairs = {}
    for idx, pm in enumerate(pair_metadata):
        plasmid_to_active_pairs.setdefault(pm["plasmid_name"], []).append(idx)

    # Each entry: (pair_indices_tensor, log_plasmid_rpk_scalar_tensor)
    # log is precomputed to avoid repeating it every forward pass.
    plasmid_groups = [
        (
            torch.tensor(indices, dtype=torch.int64, device=device),
            torch.tensor(
                np.log(plasmid_rpk_map.get(pname, 1.0) + 1e-8),
                dtype=torch.float32, device=device
            ),
        )
        for pname, indices in plasmid_to_active_pairs.items()
    ]
    print(f"[Step 3.5] Constraint structures built "
          f"({len(plasmid_groups)} unique plasmids) | Done")

    # --- 4. Standardization & Tensor Loading ---
    t0 = time.time()
    def standardize(arr):
        mean = float(np.mean(arr))
        std  = float(np.std(arr)) + 1e-8
        return (arr - mean) / std, mean, std

    l1l2_std_np, mean_l, std_l = standardize(log_l1l2_np)
    s1s2_std_np, mean_s, std_s = standardize(log_s1s2_np)
    ak2_std_np,  mean_a, std_a = standardize(log_ak2_np)

    log_l1l2 = torch.tensor(l1l2_std_np, dtype=torch.float32, device=device)
    log_s1s2 = torch.tensor(s1s2_std_np, dtype=torch.float32, device=device)
    log_ak2  = torch.tensor(ak2_std_np,  dtype=torch.float32, device=device)
    H            = torch.tensor(H_np,            dtype=torch.float32, device=device)
    pair_indices = torch.tensor(pair_indices_np, dtype=torch.int64,   device=device)
    is_plasmid_mag = (pair_indices >= 0).float()

    df = pd.DataFrame({
        "pair_type": pd.Series([r[0] for r in records], dtype="category"),
        "bin":       pd.Series([r[1] for r in records], dtype="category"),
        "l_i":  np.array([r[2] for r in records], dtype=np.int32),
        "s_i":  np.array([r[3] for r in records], dtype=np.int32),
        "l_j":  np.array([r[4] for r in records], dtype=np.int32),
        "s_j":  np.array([r[5] for r in records], dtype=np.int32),
        "a_k":  a_k,
        "H":    H_np,
        "pair_id": pair_indices_np,
    })

    del records, l1_l2, s1_s2, a_k, pair_indices_raw, pair_metadata_raw
    gc.collect()

    v_mask    = pair_indices >= 0
    valid_pids = pair_indices[v_mask]
    valid_rows = torch.where(v_mask)[0]
    print(f"[Step 4] Standardization and tensor memory allocations | Done in {time.time() - t0:.2f}s")

    # --- 4.5 Hard Constraint: delta → gamma reparametrisation (v2.3) ---
    # std_a is now available; close over it.
    #
    # For each plasmid p with candidate pair indices [k1, k2, ...]:
    #   gamma_k = delta_k + C_p
    # where C_p is solved analytically so that the constraint holds exactly:
    #   Σ_k exp(gamma_k * std_a) * a_k  =  plasmid_rpk_p
    #
    # Derivation:
    #   exp(C_p * std_a) * Σ_k exp(delta_k * std_a) * a_k = plasmid_rpk_p
    #   C_p * std_a = log(plasmid_rpk_p) - logsumexp(delta_k*std_a + log(a_k))
    #   C_p = [log(plasmid_rpk_p) - logsumexp(delta_k*std_a + log(a_k))] / std_a
    #
    # logsumexp is differentiable, so gradients flow back to delta_k.
    # Note: C_p absorbs any global shift in delta, so delta controls only
    # the RELATIVE distribution of cp across MAGs, not the absolute scale.

    log_a_k_full = torch.log(pair_bin_rpk_tensor + 1e-8)  # (num_pairs,)

    def compute_gamma_from_delta(delta_pairs):
        """
        Convert delta_pairs (optimised free params) to gamma_pairs (model input)
        by enforcing the shotgun constraint exactly for each plasmid.
        This function is called on every forward pass and is fully differentiable.
        """
        gamma = delta_pairs.clone()
        for pair_idx_grp, log_plasm_rpk in plasmid_groups:
            delta_k  = delta_pairs[pair_idx_grp]          # (K,)
            log_a_k  = log_a_k_full[pair_idx_grp]         # (K,)
            # logsumexp(delta_k * std_a + log(a_k))
            log_denom = torch.logsumexp(delta_k * std_a + log_a_k, dim=0)
            C_p = (log_plasm_rpk - log_denom) / std_a
            gamma[pair_idx_grp] = delta_k + C_p
        return gamma

    # --- 5. Likelihood Objective (operates on gamma, derived from delta) ---
    def compute_nll(betas, delta_pairs, log_alpha, boot_idx=None):
        b0, bl, bs, ba = betas[0], betas[1], betas[2], betas[3]
        alpha = torch.exp(log_alpha)

        # Apply hard constraint: derive gamma from delta every forward pass.
        gamma_pairs = compute_gamma_from_delta(delta_pairs)

        if boot_idx is None:
            l1l2, s1s2, ak2, h_obs = log_l1l2, log_s1s2, log_ak2, H
            v_rows, p_idx = valid_rows, valid_pids
            is_plasm = is_plasmid_mag
        else:
            l1l2, s1s2, ak2 = log_l1l2[boot_idx], log_s1s2[boot_idx], log_ak2[boot_idx]
            h_obs = H[boot_idx]
            p_idx_b = pair_indices[boot_idx]
            v_m    = p_idx_b >= 0
            v_rows = torch.where(v_m)[0]
            p_idx  = p_idx_b[v_m]
            is_plasm = is_plasmid_mag[boot_idx]

        pair_offset = torch.zeros_like(l1l2, device=device)
        if len(v_rows) > 0:
            pair_offset[v_rows] = gamma_pairs[p_idx]

        log_mu = (
            b0
            + (bl * l1l2)
            + (bs * s1s2)
            + ba * (ak2 + (is_plasm * pair_offset))
        )
        log_mu = torch.clamp(log_mu, min=-20.0, max=20.0)
        mu = torch.exp(log_mu)

        n       = 1.0 / torch.clamp(alpha, min=1e-8)
        p_val   = n / (n + mu)
        log_p   = torch.log(p_val + 1e-10)
        log_1_p = torch.log(1.0 - p_val + 1e-10)

        log_pmf = (
            torch.lgamma(h_obs + n)
            - torch.lgamma(n)
            - torch.lgamma(h_obs + 1.0)
            + n * log_p
            + h_obs * log_1_p
        )
        return -torch.sum(log_pmf)

    # --- 6. Model Fitting Routine ---
    def fit_model_cpu(init_betas, init_deltas, init_alpha, boot_idx=None, epochs=max_epochs,
                      converge_window=20, converge_tol=2e-4):
        betas     = init_betas.clone().detach().requires_grad_(True)
        log_alpha = init_alpha.clone().detach().requires_grad_(True)

        # Optimise delta_pairs (relative log-cp), not gamma directly.
        # Initialise at 0 so that initial gamma equals the shotgun-implied cp
        # (equal weight across MAGs, scaled to match plasmid_rpk).
        if boot_idx is None:
            delta_pairs = torch.zeros(num_pairs, device=device, requires_grad=True)
        else:
            delta_pairs = (
                init_deltas.clone().detach()
                + torch.randn(num_pairs, device=device) * 0.002
            ).requires_grad_(True)

        optimizer = torch.optim.Adam([
            {'params': [betas],       'lr': 0.02},
            {'params': [delta_pairs], 'lr': 0.03},
            {'params': [log_alpha],   'lr': 0.01},
        ])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=15
        )

        loss_history = []
        converged_at = None

        for epoch in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            loss = compute_nll(betas, delta_pairs, log_alpha, boot_idx)
            loss.backward()
            optimizer.step()
            scheduler.step(loss.item())
            loss_history.append(loss.item())

            if boot_idx is None and len(loss_history) > converge_window:
                recent_improvement   = abs(loss_history[-converge_window] - loss_history[-1])
                relative_improvement = recent_improvement / (abs(loss_history[-1]) + 1e-10)
                if relative_improvement < converge_tol:
                    converged_at = epoch + 1
                    break

        with torch.no_grad():
            betas[0].clamp_(-10.0, 10.0)
            betas[1:].clamp_(-5.0, 5.0)
            log_alpha.clamp_(-5.0, 7.0)
            # No clamp on delta_pairs: the constraint already prevents gamma
            # from drifting to extreme magnitudes, so clamping delta would
            # introduce a spurious floor on host-assignment probabilities.

        final_nll = compute_nll(betas, delta_pairs, log_alpha, boot_idx).item()

        if boot_idx is None:
            if converged_at is not None:
                print(f"[Convergence] Early stopping at epoch {converged_at}/{epochs} "
                      f"(relative NLL improvement < {converge_tol:.0e} over last {converge_window} epochs)")
            else:
                last_improvement     = abs(loss_history[-converge_window] - loss_history[-1])
                relative_improvement = last_improvement / (abs(loss_history[-1]) + 1e-10)
                print(f"[WARNING] Convergence: reached max_epochs={epochs} without converging. "
                      f"Final relative NLL improvement = {relative_improvement:.2e} "
                      f"(threshold: {converge_tol:.0e}). Consider increasing max_epochs.")

        return betas.detach(), delta_pairs.detach(), log_alpha.detach(), final_nll

    def uncenter_betas(beta_vec):
        b0_std, bl_std, bs_std, ba_std = beta_vec[0], beta_vec[1], beta_vec[2], beta_vec[3]
        bl_raw = bl_std / std_l
        bs_raw = bs_std / std_s
        ba_raw = ba_std / std_a
        b0_raw = b0_std - (bl_raw * mean_l + bs_raw * mean_s + ba_raw * mean_a)
        return np.array([b0_raw, bl_raw, bs_raw, ba_raw], dtype=np.float32)

    # --- 7. Primary Model Fit ---
    t0 = time.time()
    print(f"[Step 7] Starting primary optimization fit ({max_epochs} epochs, hard shotgun constraint)...")
    init_betas  = torch.tensor([0.0, 0.5, 0.5, 0.5], device=device)
    init_deltas = torch.zeros(num_pairs, device=device)
    init_alpha  = torch.tensor([0.0], device=device)

    betas_hat, delta_hat, alpha_log_hat, full_nll = fit_model_cpu(
        init_betas, init_deltas, init_alpha
    )

    betas_raw_hat = uncenter_betas(betas_hat.numpy())
    alpha_hat     = float(np.exp(alpha_log_hat.numpy()[0]))

    # Derive final gamma from delta using the hard constraint
    with torch.no_grad():
        gamma_hat     = compute_gamma_from_delta(delta_hat)
        gamma_hat_np  = gamma_hat.numpy()
    print(f"[Step 7] Primary model fit | Done in {time.time() - t0:.2f}s (Final NLL: {full_nll:.4f})")

    # --- 8. Vectorized Likelihood Ratio Tests ---
    # LRT uses the derived gamma values; the constraint is not re-applied during
    # the null hypothesis evaluation — we are comparing two likelihood values,
    # not two constrained models.
    t0 = time.time()
    log_cp_null     = np.log(target_cp_null)
    log_cp_null_std = log_cp_null / std_a
    raw_p_values    = np.ones(num_pairs, dtype=np.float32)
    print(f"[Step 8] Starting LRT tests against null baseline CP = {target_cp_null} "
          f"(log_cp = {log_cp_null:.4f}, log_cp_std = {log_cp_null_std:.4f})...")

    with torch.no_grad():
        testable_mask    = gamma_hat_np > log_cp_null_std
        testable_indices = np.where(testable_mask)[0]
        print(f"         Testing {len(testable_indices)} / {num_pairs} pairs with CP > {target_cp_null}...")

        if len(testable_indices) > 0:
            b0, bl, bs, ba = betas_hat[0], betas_hat[1], betas_hat[2], betas_hat[3]
            alpha = torch.exp(alpha_log_hat)
            n_val = 1.0 / torch.clamp(alpha, min=1e-8)

            base_log_mu = b0 + (bl * log_l1l2) + (bs * log_s1s2) + (ba * log_ak2)

            full_offset = torch.zeros_like(log_l1l2)
            full_offset[valid_rows] = gamma_hat[valid_pids]
            full_log_mu = base_log_mu + ba * is_plasmid_mag * full_offset

            mu_full = torch.exp(torch.clamp(full_log_mu, -20.0, 20.0))
            p_full  = n_val / (n_val + mu_full)
            nll_full_per_row = -(
                torch.lgamma(H + n_val) - torch.lgamma(n_val) - torch.lgamma(H + 1.0)
                + n_val * torch.log(p_full + 1e-10)
                + H * torch.log(1.0 - p_full + 1e-10)
            )

            for p_idx in testable_indices:
                p_rows = valid_rows[valid_pids == p_idx]
                if len(p_rows) == 0:
                    continue

                null_log_mu_pair = base_log_mu[p_rows] + ba * is_plasmid_mag[p_rows] * log_cp_null_std
                mu_null_pair     = torch.exp(torch.clamp(null_log_mu_pair, -20.0, 20.0))
                p_null_pair      = n_val / (n_val + mu_null_pair)

                nll_null_rows = -(
                    torch.lgamma(H[p_rows] + n_val) - torch.lgamma(n_val) - torch.lgamma(H[p_rows] + 1.0)
                    + n_val * torch.log(p_null_pair + 1e-10)
                    + H[p_rows] * torch.log(1.0 - p_null_pair + 1e-10)
                )

                nll_full_rows = nll_full_per_row[p_rows]
                lrt_stat = max(0.0, 2.0 * float(torch.sum(nll_null_rows - nll_full_rows).item()))
                raw_p_values[p_idx] = float(1.0 - chi2.cdf(lrt_stat, df=1))

    if num_pairs > 0:
        rejected, q_values, _, _ = multipletests(raw_p_values, alpha=fdr_alpha, method='fdr_bh')
    else:
        rejected, q_values = np.array([]), np.array([])
    print(f"[Step 8] Vectorized LRT calculations & FDR correction | Done in {time.time() - t0:.2f}s")

    # --- 9. Non-parametric Bootstrapping ---
    t0 = time.time()
    print(f"[Step 9] Starting {B} non-parametric bootstrap iterations "
          f"(cluster bootstrap by bin, boot_epochs={boot_epochs})...")
    n_rows = len(df)
    boot_betas_list  = []
    boot_gammas_list = []  # store derived gamma (not delta) for cp CI consistency

    bin_labels    = df["bin"].values
    unique_bins   = list(df["bin"].cat.categories)
    bin_to_rows   = {b: np.where(bin_labels == b)[0] for b in unique_bins}
    num_bins      = len(unique_bins)
    unique_bins_arr = np.array(unique_bins)

    for b_iter in range(B):
        b_t0 = time.time()
        rng = np.random.default_rng(seed=b_iter)

        sampled_bins  = rng.choice(num_bins, size=num_bins, replace=True)
        boot_row_list = [bin_to_rows[unique_bins_arr[b]] for b in sampled_bins]
        boot_rows_np  = np.concatenate(boot_row_list)
        if len(boot_rows_np) > n_rows:
            boot_rows_np = rng.choice(boot_rows_np, size=n_rows, replace=False)
        boot_idx = torch.tensor(boot_rows_np, dtype=torch.int64, device=device)

        b_betas, b_deltas, b_alpha, _ = fit_model_cpu(
            betas_hat, delta_hat, alpha_log_hat, boot_idx=boot_idx, epochs=boot_epochs
        )

        # Derive gamma from bootstrapped delta using the hard constraint
        with torch.no_grad():
            b_gammas = compute_gamma_from_delta(b_deltas)

        b_beta_raw_np = uncenter_betas(b_betas.numpy())
        b_alpha_val   = float(np.exp(b_alpha.numpy()[0]))

        boot_betas_list.append(np.append(b_beta_raw_np, b_alpha_val))
        boot_gammas_list.append(b_gammas.numpy())
        print(f"         --> Bootstrap {b_iter+1:02d}/{B:02d} completed in {time.time() - b_t0:.2f}s")

    boot_betas_arr  = np.array(boot_betas_list)  if len(boot_betas_list)  > 0 else np.zeros((0, 5))
    boot_gammas_arr = np.array(boot_gammas_list) if len(boot_gammas_list) > 0 else np.zeros((0, num_pairs))
    print(f"[Step 9] All bootstrap iterations completed | Done in {time.time() - t0:.2f}s")

    # --- 10. Output DataFrames Construction ---
    t0 = time.time()
    beta_names = ["b0", "bl", "bs", "ba", "alpha"]
    beta_hats  = list(betas_raw_hat) + [alpha_hat]
    beta_summary = []

    for i, (name, hat) in enumerate(zip(beta_names, beta_hats)):
        if B > 0 and boot_betas_arr.shape[0] > 0:
            q2p5 = float(np.percentile(boot_betas_arr[:, i], 2.5))
            q25  = float(np.percentile(boot_betas_arr[:, i], 25))
            q50  = float(np.percentile(boot_betas_arr[:, i], 50))
            q75  = float(np.percentile(boot_betas_arr[:, i], 75))
            q97p5= float(np.percentile(boot_betas_arr[:, i], 97.5))
            sd   = float(np.std(boot_betas_arr[:, i]))
        else:
            q2p5 = np.nan
            q25  = np.nan
            q50  = np.nan
            q75  = np.nan
            q97p5= np.nan
            sd   = np.nan

        beta_summary.append({
            "parameter": name,
            "estimate":  float(hat),
            "boot_q2p5":  q2p5,
            "boot_q25":   q25,
            "boot_q50":   q50,
            "boot_q75":   q75,
            "boot_q97p5": q97p5,
            "boot_sd":    sd,
        })
    df_betas      = pd.DataFrame(beta_summary)
    boot_betas_df = pd.DataFrame(boot_betas_arr, columns=beta_names)

    results_list = []
    for idx, pm in enumerate(pair_metadata):
        key          = pm["pair_key"]
        is_confirmed = rejected[idx]
        q_val        = q_values[idx]

        # gamma_hat is already in standardized space with constraint applied
        cp_point = float(np.exp(gamma_hat_np[idx] * std_a))

        if B > 0 and boot_gammas_arr.shape[0] > 0:
            cp_dist  = np.exp(boot_gammas_arr[:, idx] * std_a)
            cp_q2p5  = float(np.percentile(cp_dist, 2.5))
            cp_q25   = float(np.percentile(cp_dist, 25))
            cp_q50   = float(np.percentile(cp_dist, 50))
            cp_q75   = float(np.percentile(cp_dist, 75))
            cp_q97p5 = float(np.percentile(cp_dist, 97.5))
            cp_sd    = float(np.std(cp_dist))
        else:
            cp_q2p5  = np.nan
            cp_q25   = np.nan
            cp_q50   = np.nan
            cp_q75   = np.nan
            cp_q97p5 = np.nan
            cp_sd    = np.nan

        total_contacts = pair_total_contacts.get(idx, 0)

        results_list.append({
            "plasmid_name":   pm["plasmid_name"],
            "bin_name":       pm["bin_name"],
            "pair_key":       key,
            "status":         "CONFIRMED" if is_confirmed else "NOISE",
            "cp_estimate":    cp_point,
            "boot_q2p5":  cp_q2p5,
            "boot_q25":   cp_q25,
            "boot_q50":   cp_q50,
            "boot_q75":   cp_q75,
            "boot_q97p5": cp_q97p5,
            "boot_sd":    cp_sd,
            "p_value":        float(raw_p_values[idx]),
            "q_value":        float(q_val),
            "total_contacts": total_contacts,
            "low_confidence": total_contacts < 10,
        })

    pair_results = pd.DataFrame(results_list)
    print(f"[Step 10] DataFrame formatting & garbage collection | Done in {time.time() - t0:.2f}s")

    total_time = time.time() - total_start_time
    print(f"==================================================")
    print(f"[SUCCESS] CopyN v2.3 Completed in {total_time:.2f}s ({total_time / 60.0:.2f} min)")
    print(f"==================================================")
    gc.collect()

    return df, df_betas, pair_results, boot_betas_df
    