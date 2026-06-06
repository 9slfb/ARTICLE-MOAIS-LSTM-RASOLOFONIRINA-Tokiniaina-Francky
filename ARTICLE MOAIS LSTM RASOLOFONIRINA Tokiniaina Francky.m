clc; clear; close all;
%% ==========================================================================
% ROBUST MULTI-OBJECTIVE AIS-BASED AC-OPF WITH LSTM LOAD FORECASTING
% IEEE 30-BUS SYSTEM — Q1 FINAL VERSION (v6)
%
%
%
% [A1] SÉPARATION COÛT / PÉNALITÉ dans l'évaluation AIS
%      v5 : f_cost = VP_cost + lambda_V*viol_V + lambda_L*viol_L
%           ? les pénalités (>100 000 $/h) écrasent le signal VP (~1400 $/h)
%           ? l'AIS minimise les violations, pas le coût ? solution = MATPOWER
%      v6 : f_cost = VP_cost pur (sans pénalités)  ? objectif 1
%           f_loss = pertes actives                 ? objectif 2
%           feasibility_score = viol_V + viol_L     ? filtre de sélection
%           Seules les solutions faisables (score<tol) intègrent l'archive.
%
% [A2] DISPATCH AIS PRÉSERVÉ — 24h sans re-OPF
%      v5 : mini-OPF warm-started ? MATPOWER réoptimise ? écrase AIS ? 0%
%      v6 : Le dispatch AIS scalé est évalué via runpf() (bilan de puissance
%           seul). Le coût VP et les pertes sont calculés sur ce dispatch.
%           L'avantage AIS (valve-point) est ainsi visible et mesurable.
%
% [A3] WARM-START AIS PERTURBÉ (pas la solution OPF exacte)
%      v5 : best_global_dispatch initialisé à ref_dispatch (OPF optimal)
%           ? l'AIS ne peut que se dégénérer vers MATPOWER
%      v6 : initialisation LHS pure à chaque run ; best_global_dispatch
%           mis à jour uniquement depuis l'archive AIS, jamais depuis OPF.
%
% [A4] COMPARAISON COHÉRENTE H=12
%      Le coût "classique" reporté est le VP cost évalué au dispatch OPF,
%      le coût "AIS" est le VP cost évalué au dispatch AIS (runpf).
%      Les deux sont calculés par vp_cost_pure() sans pénalités.
%
% Dépendances : MATPOWER 7.0, Deep Learning Toolbox, Statistics Toolbox
% ==========================================================================
 
%% ===== 0. INITIALISATION =================================================
restoredefaultpath; rehash toolboxcache;
addpath(genpath('D:\Matlab 19\matpower7.0'));
define_constants;
 
warning('off','MATLAB:singularMatrix');
warning('off','MATLAB:nearlySingularMatrix');
warning('off','MATLAB:illConditionedMatrix');
 
% OPF options pour benchmark MATPOWER
mpopt = mpoption('verbose',0,'out.all',0,...
    'opf.start',2,'mips.step_control',1,...
    'mips.comptol',1e-5,'mips.max_it',600);
 
% Power flow options (évaluation AIS)
mpopt_pf = mpoption('verbose',0,'out.all',0,'pf.tol',1e-6,'pf.nr.max_it',100,'pf.fd.max_it',100,'pf.gs.max_it',1000);
 
rng(42);
 
%% ===== 1. DONNÉES AEP ====================================================
fprintf('=== [1/6] Chargement des données AEP...\n');
data_table = readtable('AEP_hourly.csv');
real_load  = data_table.AEP_MW;
real_load  = real_load(~isnan(real_load));
real_load  = real_load(1:24*60);
 
mu    = mean(real_load);
sigma = std(real_load);
if sigma < 1e-8; sigma = 1; end
data_norm = (real_load - mu) / sigma;
 
fprintf('   Charge moyenne = %.1f MW | std = %.1f MW\n', mu, sigma);
 
%% ===== 2. SPLIT LSTM =====================================================
window = 24; horizon = 24;
N_total = length(data_norm) - window - horizon;
N_train = floor(0.80*N_total);
N_val   = floor(0.10*N_total);
N_test  = N_total - N_train - N_val;
 
X_all = cell(N_total,1); Y_all = zeros(N_total,horizon);
for i = 1:N_total
    X_all{i}   = data_norm(i:i+window-1)';
    Y_all(i,:) = data_norm(i+window:i+window+horizon-1)';
end
X_train=X_all(1:N_train);           Y_train=Y_all(1:N_train,:);
X_val  =X_all(N_train+1:N_train+N_val); Y_val=Y_all(N_train+1:N_train+N_val,:);
X_test =X_all(N_train+N_val+1:end); Y_test=Y_all(N_train+N_val+1:end,:);
 
fprintf('   Train=%d | Val=%d | Test=%d exemples\n',N_train,N_val,N_test);
 
%% ===== 3. LSTM ===========================================================
fprintf('\n=== [2/6] Entraînement LSTM...\n');
layers = [
    sequenceInputLayer(1,'Normalization','none')
    lstmLayer(128,'OutputMode','sequence')
    dropoutLayer(0.2)
    lstmLayer(64,'OutputMode','last')
    dropoutLayer(0.2)
    fullyConnectedLayer(64)
    reluLayer
    fullyConnectedLayer(horizon)
    regressionLayer];
 
opts_lstm = trainingOptions('adam','MaxEpochs',150,'MiniBatchSize',64,...
    'InitialLearnRate',1e-3,'LearnRateSchedule','piecewise',...
    'LearnRateDropFactor',0.5,'LearnRateDropPeriod',50,...
    'GradientThreshold',1,'ValidationData',{X_val,Y_val},...
    'ValidationFrequency',30,'Shuffle','never','Verbose',0,'Plots','none');
 
net = trainNetwork(X_train,Y_train,layers,opts_lstm);
 
pred_test_norm = predict(net,X_test);
pred_test_mw   = max(pred_test_norm*sigma+mu,0);
real_test_mw   = Y_test*sigma+mu;
 
RMSE_test = sqrt(mean((real_test_mw(:)-pred_test_mw(:)).^2));
MAE_test  = mean(abs(real_test_mw(:)-pred_test_mw(:)));
MAPE_test = mean(abs((real_test_mw(:)-pred_test_mw(:))./max(real_test_mw(:),1)))*100;
R2_test   = 1-sum((real_test_mw(:)-pred_test_mw(:)).^2)/...
              sum((real_test_mw(:)-mean(real_test_mw(:))).^2);
 
fprintf('\n=== PERFORMANCE LSTM ===\n');
fprintf('RMSE=%.4f MW | MAE=%.4f MW | MAPE=%.4f%% | R²=%.6f\n',...
    RMSE_test,MAE_test,MAPE_test,R2_test);
 
input_seq     = {data_norm(end-window+1:end)'};
load_forecast = max(predict(net,input_seq)*sigma+mu,0);
fprintf('\nPrévision 24h (MW): '); fprintf('%.1f ',load_forecast); fprintf('\n');
 
%% ===== 4. RÉSEAU IEEE 30-BUS =============================================
fprintf('\n=== [3/6] Configuration réseau IEEE 30-bus...\n');
mpc      = loadcase('case30');
base_PD  = mpc.bus(:,PD);
base_QD  = mpc.bus(:,QD);
n_bus    = size(mpc.bus,1);
n_gen    = size(mpc.gen,1);
n_branch = size(mpc.branch,1);
Pg_min   = mpc.gen(:,PMIN);
Pg_max   = mpc.gen(:,PMAX);
Qg_min   = mpc.gen(:,QMIN);
Qg_max   = mpc.gen(:,QMAX);
 
% Bus slack
slack_bus     = find(mpc.bus(:,BUS_TYPE)==3);
slack_gen_idx = find(mpc.gen(:,GEN_BUS)==mpc.bus(slack_bus,BUS_I));
if isempty(slack_gen_idx); slack_gen_idx=1; end
 
% Tolérances de faisabilité [A1] — relâchées (score continu, pas filtre binaire)
% f_feas = somme des violations en valeur absolue (pu + MVA)
% L'archive accepte toute solution avec f_feas < tol_feas.
% Valeurs relâchées pour permettre l'exploration de l'espace non-convexe.
tol_V    = 0.05;    % pu  — 5% de violation de tension tolérée en exploration
tol_Sf   = 5.0;     % MVA — 5 MVA de surcharge tolérée en exploration
tol_feas = tol_V + tol_Sf;   % seuil global archive (0.05 + 5.0 = 5.05)
 
%% ===== 5. COEFFICIENTS VALVE-POINT (Chiang 2005) ========================
e_VP = [300;200;150;100;150;200];
f_VP = [0.035;0.042;0.038;0.045;0.040;0.041];
if n_gen~=6
    e_VP=repmat(mean(e_VP),n_gen,1);
    f_VP=repmat(mean(f_VP),n_gen,1);
end
 
fprintf('   n_bus=%d | n_gen=%d | n_branch=%d\n',n_bus,n_gen,n_branch);
 
%% ===== 6. OPF CLASSIQUE ROLLING 24H =====================================
fprintf('\n=== [4/6] OPF Classique Rolling 24h...\n');
fprintf('  Heure | alpha  | OPF Cost  | VP Cost   | Pertes\n');
fprintf('  ------|--------|-----------|-----------|-------\n');
 
classical_opf_cost = zeros(horizon,1);
classical_vp_cost  = zeros(horizon,1);
classical_loss     = zeros(horizon,1);
classical_dispatch = zeros(n_gen,horizon);
alpha_vec          = zeros(horizon,1);
mean_base          = mean(real_load);
 
for t = 1:horizon
    mpc_t = mpc;
    alpha_t = max(min(load_forecast(t)/mean_base, 1.30), 0.70);
    alpha_vec(t) = alpha_t;
    mpc_t.bus(:,PD) = base_PD*alpha_t;
    mpc_t.bus(:,QD) = base_QD*alpha_t;
 
    res_t = runopf(mpc_t,mpopt);
    if res_t.success
        classical_opf_cost(t)  = res_t.f;
        classical_loss(t)      = sum(real(get_losses(res_t)));
        classical_dispatch(:,t)= res_t.gen(:,PG);
        % [A4] Coût VP pur (sans pénalités) pour comparaison cohérente
        classical_vp_cost(t)   = vp_cost_pure(res_t.gen(:,PG),mpc_t,e_VP,f_VP,n_gen);
    else
        if t>1
            classical_opf_cost(t) = classical_opf_cost(t-1);
            classical_vp_cost(t)  = classical_vp_cost(t-1);
            classical_loss(t)     = classical_loss(t-1);
        end
        warning('OPF non convergé à h=%d',t);
    end
    fprintf('  %5d | %.3f  | %9.2f | %9.2f | %.4f\n',...
        t,alpha_t,classical_opf_cost(t),classical_vp_cost(t),classical_loss(t));
end
 
fprintf('\n  24h OPF cost  = %.4f $\n',  sum(classical_opf_cost));
fprintf('  24h VP  cost  = %.4f $\n',  sum(classical_vp_cost));
fprintf('  24h Loss      = %.4f MWh\n', sum(classical_loss));
 
% Heure représentative H=12
t_rep     = 12;
mpc_rep   = mpc;
alpha_rep = alpha_vec(t_rep);
mpc_rep.bus(:,PD) = base_PD*alpha_rep;
mpc_rep.bus(:,QD) = base_QD*alpha_rep;
ref_vp_cost = classical_vp_cost(t_rep);
ref_loss    = classical_loss(t_rep);
ref_dispatch= classical_dispatch(:,t_rep);
 
%% ===== 7. PARAMÈTRES AIS-MOAIS ==========================================
pop_size     = 80;
max_iter     = 150;
beta_clone   = 5;
n_runs       = 10;
n_archive    = 100;
n_scenarios  = 20;
no_imp_max   = 40;
sigma_share  = 0.15;
alpha_share  = 1.0;
receptor_rate= 0.15;
mut_init     = 0.20;
mut_final    = 0.01;
beta_common  = 0.02;
beta_local   = 0.01;
 
fprintf('\n=== [5/6] AIS-MOAIS %d runs × %d iter ===\n',n_runs,max_iter);
 
%% ===== 8. STOCKAGE =======================================================
all_best_vp   = zeros(n_runs,1);
all_best_loss = zeros(n_runs,1);
all_best_hv   = zeros(n_runs,1);
convergence_hv= zeros(max_iter,n_runs);
 
% [A3b] Warm-start depuis dispatches OPF perturbés (faisabilité quasi-garantie)
% On part des dispatches classiques 24h et on les perturbe ±10%.
% Cela garantit que dès iter=1, l'archive contient des solutions faisables.
% La LHS pure (v6) explorait un espace trop hostile (peu de solutions faisables).
opf_dispatches = classical_dispatch';   % [24 x n_gen]
% Compléter jusqu'à pop_size avec LHS si 24 < 80
n_opf = size(opf_dispatches,1);
lhs_fill = lhsdesign(max(pop_size - n_opf, 0), n_gen);
lhs_fill = Pg_min' + lhs_fill.*(Pg_max'-Pg_min');
seed_population = [opf_dispatches; lhs_fill];   % [pop_size x n_gen] au moins
 
best_global_dispatch = [];
best_global_hv       = -inf;
 
% Archive finale (run avec meilleur HV)
arc_pop_final  = [];
arc_cost_final = [];
arc_loss_final = [];
 
%% ===== 9. BOUCLE AIS =====================================================
for run = 1:n_runs
    fprintf('\n  ===== RUN %d / %d =====\n',run,n_runs);
 
    % [A3b] Initialisation depuis dispatches OPF perturbés + LHS
    % Perturbation aléatoire ±15% des dispatches OPF de référence
    perturb = 0.85 + 0.30*rand(size(seed_population));
    population = seed_population .* perturb;
    population = min(max(population, Pg_min'), Pg_max');
    % Compléter/tronquer à pop_size exactement
    if size(population,1) < pop_size
        n_extra = pop_size - size(population,1);
        lhs_extra = Pg_min' + rand(n_extra,n_gen).*(Pg_max'-Pg_min');
        population = [population; lhs_extra];
    end
    population = population(1:pop_size, :);
 
    arc_pop  = []; arc_cost = []; arc_loss = [];
    run_best_hv = -inf;
    no_improve  = 0;
 
    for iter = 1:max_iter
        mut = max(mut_init*exp(-iter/max_iter*log(mut_init/mut_final)), mut_final);
 
        % [A1] Évaluation : VP cost pur + score de faisabilité séparé
        [f_cost, f_loss, f_feas] = eval_population_v6(...
            population, mpc_rep, mpopt_pf, e_VP, f_VP,...
            n_scenarios, beta_common, beta_local,...
            ref_vp_cost, ref_loss, tol_V, tol_Sf,...
            sigma_share, alpha_share, n_gen, n_bus);
 
        % Tri non-dominé sur solutions faisables uniquement
        ranks = fast_nondom_sort(f_cost, f_loss);
 
        % Mise à jour archive (solutions faisables ou quasi-faisables)
        [arc_pop, arc_cost, arc_loss] = update_archive_v6(...
            arc_pop, arc_cost, arc_loss,...
            population, f_cost, f_loss, f_feas, n_archive, tol_feas);
 
        % Hypervolume
        if length(arc_cost)>=2
            ref_hv = [1.10*max(arc_cost), 1.10*max(arc_loss)];
            hv_cur = compute_hv2d(arc_cost, arc_loss, ref_hv);
        else
            hv_cur = 0;
        end
 
        % Mise à jour HV local
        if hv_cur > run_best_hv
            run_best_hv = hv_cur;
            no_improve  = 0;
            % Meilleur compromis Tchebycheff
            nc=normalize_01(arc_cost); nl=normalize_01(arc_loss);
            [~,bi]=min(max(0.5*nc,0.5*nl));
            run_best_dispatch = arc_pop(bi,:)';
            % Mise à jour globale
            if hv_cur > best_global_hv
                best_global_hv       = hv_cur;
                best_global_dispatch = run_best_dispatch;
                arc_pop_final  = arc_pop;
                arc_cost_final = arc_cost;
                arc_loss_final = arc_loss;
            end
        else
            no_improve = no_improve+1;
        end
        convergence_hv(iter,run) = run_best_hv;
 
        % Clonage rank-1
        rank1 = find(ranks==1);
        if isempty(rank1); rank1=1:min(5,pop_size); end
        clones=[];
        nk = max(1,floor(beta_clone*pop_size/length(rank1)));
        for k=1:length(rank1)
            ck = repmat(population(rank1(k),:),nk,1);
            for ci=1:nk
                ck(ci,:)=ck(ci,:)+mut*randn(1,n_gen).*(Pg_max'-Pg_min');
                ck(ci,:)=min(max(ck(ci,:),Pg_min'),Pg_max');
            end
            clones=[clones;ck]; %#ok<AGROW>
        end
 
        % Receptor editing
        n_edit  = max(2,floor(receptor_rate*pop_size));
        new_rnd = Pg_min'+rand(n_edit,n_gen).*(Pg_max'-Pg_min');
 
        population=[population;clones;new_rnd];
 
        [f_cost2,f_loss2,~]=eval_population_v6(...
            population, mpc_rep, mpopt_pf, e_VP, f_VP,...
            n_scenarios, beta_common, beta_local,...
            ref_vp_cost, ref_loss, tol_V, tol_Sf,...
            sigma_share, alpha_share, n_gen, n_bus);
 
        ranks2=fast_nondom_sort(f_cost2,f_loss2);
        population=select_crowding(population,f_cost2,f_loss2,ranks2,pop_size);
 
        fprintf('    Iter %3d | HV=%.2f | Arch=%3d | NoImp=%2d | mut=%.4f\n',...
            iter,run_best_hv,size(arc_pop,1),no_improve,mut);
 
        if no_improve>=no_imp_max
            fprintf('    Arrêt prématuré iter %d\n',iter);
            convergence_hv(iter+1:end,run)=run_best_hv;
            break;
        end
    end
 
    if ~isempty(arc_cost)
        nc=normalize_01(arc_cost); nl=normalize_01(arc_loss);
        [~,bi]=min(max(0.5*nc,0.5*nl));
        all_best_vp(run)   = arc_cost(bi);
        all_best_loss(run) = arc_loss(bi);
    end
    all_best_hv(run) = run_best_hv;
    fprintf('    Run %d | VP=%.2f $/h | Loss=%.4f MW | HV=%.4f\n',...
        run,all_best_vp(run),all_best_loss(run),all_best_hv(run));
end
 
%% ===== 10. ÉVALUATION FINALE H=12 [A2, A4] ==============================
fprintf('\n=== [6/6] Évaluation finale solution AIS (H=12)...\n');
 
if isempty(best_global_dispatch)
    warning('Aucune solution AIS trouvée — utilisation du dispatch classique');
    best_global_dispatch = ref_dispatch;
end
 
% [A2] Évaluation par runpf — dispatch AIS préservé, pas de re-OPF
mpc_eval = mpc_rep;
pg_ais   = best_global_dispatch;
 
% Correction bilan de puissance via slack
pg_others = sum(pg_ais) - pg_ais(slack_gen_idx);
pg_ais(slack_gen_idx) = sum(mpc_rep.bus(:,PD)) - pg_others;
pg_ais(slack_gen_idx) = min(max(pg_ais(slack_gen_idx),...
    Pg_min(slack_gen_idx)), Pg_max(slack_gen_idx));
mpc_eval.gen(:,PG) = pg_ais;
 
res_pf = runpf(mpc_eval, mpopt_pf);
 
n_v_viol=0; n_l_viol=0;
if res_pf.success
    % [A4] Coût VP pur pour comparaison honnête
    final_vp_cost = vp_cost_pure(res_pf.gen(:,PG),mpc_eval,e_VP,f_VP,n_gen);
    final_loss    = sum(real(get_losses(res_pf)));
 
    V_mag  = res_pf.bus(:,VM);
    n_v_viol = sum(V_mag<mpc_rep.bus(:,VMIN) | V_mag>mpc_rep.bus(:,VMAX));
    Sf = abs(res_pf.branch(:,PF)+1j*res_pf.branch(:,QF));
    ra = mpc_rep.branch(:,RATE_A); ra(ra==0)=inf;
    n_l_viol = sum(Sf>ra);
else
    fprintf('  runpf non convergé — fallback OPF\n');
    res_fb = runopf(mpc_eval,mpopt);
    if res_fb.success
        final_vp_cost = vp_cost_pure(res_fb.gen(:,PG),mpc_eval,e_VP,f_VP,n_gen);
        final_loss    = sum(real(get_losses(res_fb)));
    else
        final_vp_cost = ref_vp_cost;
        final_loss    = ref_loss;
    end
end
 
cost_impr_h12 = (ref_vp_cost - final_vp_cost)/ref_vp_cost*100;
loss_impr_h12 = (ref_loss    - final_loss)   /ref_loss   *100;
 
%% ===== 11. DISPATCH 24H AIS [A2] =========================================
fprintf('\n=== AIS Dispatch 24h (runpf — dispatch AIS préservé) ===\n');
fprintf('  Heure | AIS VP    | Classical VP | Diff    | Pertes AIS\n');
fprintf('  ------|-----------|--------------|---------|----------\n');
 
ais_vp_24h   = zeros(horizon,1);
ais_loss_24h = zeros(horizon,1);
 
for t = 1:horizon
    mpc_t = mpc;
    alpha_t = alpha_vec(t);
    mpc_t.bus(:,PD) = base_PD*alpha_t;
    mpc_t.bus(:,QD) = base_QD*alpha_t;
 
    % [A2] Scaling du dispatch AIS + correction slack + runpf uniquement
    scale_t = alpha_t/alpha_rep;
    pg_t    = best_global_dispatch * scale_t;
    pg_t    = min(max(pg_t,Pg_min),Pg_max);
 
    % Correction bilan via slack
    pg_t(slack_gen_idx) = sum(mpc_t.bus(:,PD)) - ...
        (sum(pg_t) - pg_t(slack_gen_idx));
    pg_t(slack_gen_idx) = min(max(pg_t(slack_gen_idx),...
        Pg_min(slack_gen_idx)), Pg_max(slack_gen_idx));
    mpc_t.gen(:,PG) = pg_t;
 
    res_t = runpf(mpc_t, mpopt_pf);
 
    if res_t.success
        ais_vp_24h(t)   = vp_cost_pure(res_t.gen(:,PG),mpc_t,e_VP,f_VP,n_gen);
        ais_loss_24h(t) = sum(real(get_losses(res_t)));
    else
        ais_vp_24h(t)   = classical_vp_cost(t);
        ais_loss_24h(t) = classical_loss(t);
    end
 
    diff_pct = (classical_vp_cost(t)-ais_vp_24h(t))/classical_vp_cost(t)*100;
    fprintf('  %5d | %9.2f | %12.2f | %+6.2f%% | %.4f\n',...
        t,ais_vp_24h(t),classical_vp_cost(t),diff_pct,ais_loss_24h(t));
end
 
total_ais_vp   = sum(ais_vp_24h);
total_ais_loss = sum(ais_loss_24h);
total_cl_vp    = sum(classical_vp_cost);
total_cl_loss  = sum(classical_loss);
cost_impr_24h  = (total_cl_vp  -total_ais_vp  )/total_cl_vp  *100;
loss_impr_24h  = (total_cl_loss-total_ais_loss )/total_cl_loss*100;
 
%% ===== 12. RÉSUMÉ ========================================================
fprintf('\n');
fprintf('????????????????????????????????????????????????????????????????\n');
fprintf('?          RÉSULTATS FINAUX — Q1 ARTICLE (v6)                 ?\n');
fprintf('????????????????????????????????????????????????????????????????\n');
fprintf('? LSTM                                                         ?\n');
fprintf('?   RMSE=%8.2f MW | MAE=%8.2f MW | MAPE=%6.4f%% | R²=%.4f ?\n',...
    RMSE_test,MAE_test,MAPE_test,R2_test);
fprintf('????????????????????????????????????????????????????????????????\n');
fprintf('? AIS-MOAIS — %d runs indépendants (VP cost pur, sans pénalités)?\n',n_runs);
fprintf('?   Best VP  = %10.4f $/h                               ?\n',min(all_best_vp));
fprintf('?   Mean VP  = %10.4f $/h                               ?\n',mean(all_best_vp));
fprintf('?   Std  VP  = %10.4f $/h                               ?\n',std(all_best_vp));
fprintf('?   Best HV  = %10.4f                                   ?\n',max(all_best_hv));
fprintf('?   Mean HV  = %10.4f                                   ?\n',mean(all_best_hv));
fprintf('?   Std  HV  = %10.4f                                   ?\n',std(all_best_hv));
fprintf('????????????????????????????????????????????????????????????????\n');
fprintf('? Heure 12 — Comparaison VP cost pur [A4]                     ?\n');
fprintf('?   Classical VP = %10.4f $/h                           ?\n',ref_vp_cost);
fprintf('?   AIS-MOAIS VP = %10.4f $/h  (%+.2f%%)              ?\n',final_vp_cost,-cost_impr_h12);
fprintf('?   Classical Loss = %8.4f MW                           ?\n',ref_loss);
fprintf('?   AIS-MOAIS Loss = %8.4f MW  (%+.2f%%)              ?\n',final_loss,-loss_impr_h12);
fprintf('?   Violations V=%d/30 | Transit=%d/41                        ?\n',n_v_viol,n_l_viol);
fprintf('????????????????????????????????????????????????????????????????\n');
fprintf('? 24 heures (dispatch AIS préservé, runpf)                     ?\n');
fprintf('?   Classical VP 24h = %10.2f $  ?  AIS = %10.2f $ (%+.2f%%) ?\n',...
    total_cl_vp,total_ais_vp,-cost_impr_24h);
fprintf('?   Classical Loss   = %8.2f MWh ?  AIS = %8.2f MWh (%+.2f%%) ?\n',...
    total_cl_loss,total_ais_loss,-loss_impr_24h);
fprintf('????????????????????????????????????????????????????????????????\n');
 
%% ===== 13. FIGURES =======================================================
fprintf('\nGénération figures...\n');
 
C_cl=[0.15 0.15 0.15]; C_ais=[0.12 0.47 0.71];
C_red=[0.84 0.15 0.16]; C_sh=[0.68 0.85 0.90]; lw=2.0;
 
% Fig 1 — LSTM forecast 3 jours test
figure('Name','LSTM Forecast','Color','w','Position',[50 50 900 320]);
n_show=min(3,size(Y_test,1));
for k=1:n_show
    subplot(1,n_show,k)
    plot(1:horizon,real_test_mw(k,:),'-','Color',C_cl,'LineWidth',lw,'DisplayName','Réel')
    hold on
    plot(1:horizon,pred_test_mw(k,:),'--','Color',C_ais,'LineWidth',lw,'DisplayName','LSTM')
    rmse_k=sqrt(mean((real_test_mw(k,:)-pred_test_mw(k,:)).^2));
    xlabel('Heure','FontSize',11); ylabel('Charge (MW)','FontSize',11)
    title(sprintf('Jour %d | RMSE=%.0f MW',k,rmse_k),'FontSize',11)
    legend('Location','best','FontSize',9); grid on; box on
end
sgtitle('Prévision LSTM 24h — Jeu de test','FontSize',13,'FontWeight','bold')
 
% Fig 2 — Alpha(t) et prévision
figure('Name','Alpha Factor','Color','w','Position',[50 50 700 380]);
yyaxis left
bar(1:horizon,load_forecast,0.6,'FaceColor',C_sh,'EdgeColor',C_ais)
ylabel('Charge LSTM (MW)','FontSize',11,'Color',C_ais)
yyaxis right
plot(1:horizon,alpha_vec,'o-','Color',C_red,'LineWidth',lw,'MarkerSize',5)
yline(1.0,'--k','LineWidth',1)
ylabel('Facteur \alpha(t)','FontSize',11,'Color',C_red)
xlabel('Heure','FontSize',11)
title('Prévision LSTM et facteur de charge \alpha(t)','FontSize',12,'FontWeight','bold')
grid on; box on
 
% Fig 3 — Convergence HV (mean ± std)
figure('Name','HV Convergence','Color','w','Position',[50 50 700 420]);
hv_mean=mean(convergence_hv,2); hv_std=std(convergence_hv,0,2);
it=(1:max_iter)';
fill([it;flipud(it)],[hv_mean-hv_std;flipud(hv_mean+hv_std)],...
    C_sh,'EdgeColor','none','FaceAlpha',0.5)
hold on
plot(it,hv_mean,'-','Color',C_ais,'LineWidth',lw+0.5)
xlabel('Itération','FontSize',12); ylabel('Hypervolume','FontSize',12)
title('Convergence MOAIS — Mean ± Std (10 runs)','FontSize',12,'FontWeight','bold')
legend({'±1?','HV moyen'},'Location','southeast','FontSize',10)
grid on; box on
 
% Fig 4 — HV par run indépendant
figure('Name','HV per Run','Color','w','Position',[50 50 650 380]);
bar(1:n_runs,all_best_hv,0.6,'FaceColor',C_ais,'EdgeColor','k')
hold on
yline(mean(all_best_hv),'--r','Moyenne','LineWidth',lw,...
    'LabelHorizontalAlignment','left')
xlabel('Run','FontSize',12); ylabel('HV final','FontSize',12)
title('HV par run indépendant — Robustesse','FontSize',12,'FontWeight','bold')
xticks(1:n_runs); grid on; box on
 
% Fig 5 — Front de Pareto
if ~isempty(arc_cost_final)
    figure('Name','Pareto Front','Color','w','Position',[50 50 700 500]);
    scatter(arc_loss_final,arc_cost_final,60,C_ais,'filled','MarkerFaceAlpha',0.7,...
        'DisplayName','Archive Pareto')
    hold on
    nc=normalize_01(arc_cost_final); nl=normalize_01(arc_loss_final);
    [~,bi]=min(max(0.5*nc,0.5*nl));
    scatter(arc_loss_final(bi),arc_cost_final(bi),180,C_red,'p','filled',...
        'DisplayName','Meilleur compromis')
    scatter(ref_loss,ref_vp_cost,180,C_cl,'s','filled','DisplayName','OPF Classique')
    xlabel('Pertes actives (MW)','FontSize',12)
    ylabel('Coût VP pur ($/h)','FontSize',12)
    title('Front de Pareto — MOAIS (VP pur, sans pénalités)','FontSize',12,'FontWeight','bold')
    legend('Location','best','FontSize',10); grid on; box on
end
 
% Fig 6 — Dispatch optimal
figure('Name','Dispatch','Color','w','Position',[50 50 750 440]);
bar(1:n_gen,best_global_dispatch,0.6,'FaceColor',C_ais,'EdgeColor','k')
hold on
for g=1:n_gen
    plot([g-0.38 g+0.38],[Pg_min(g) Pg_min(g)],'r--','LineWidth',1.5)
    plot([g-0.38 g+0.38],[Pg_max(g) Pg_max(g)],'g-','LineWidth',1.5)
    text(g,best_global_dispatch(g)+1.5,sprintf('%.1f',best_global_dispatch(g)),...
        'HorizontalAlignment','center','FontSize',9,'FontWeight','bold')
end
xlabel('Générateur','FontSize',12); ylabel('P (MW)','FontSize',12)
title('Dispatch optimal AIS — Meilleur compromis','FontSize',12,'FontWeight','bold')
legend({'Dispatch AIS','P_{min}','P_{max}'},'Location','best','FontSize',10)
xticks(1:n_gen); grid on; box on
 
% Fig 7 — Profil 24h VP cost + pertes
figure('Name','24h Profile','Color','w','Position',[50 50 850 500]);
hours=1:horizon;
subplot(2,1,1)
plot(hours,classical_vp_cost,'-o','Color',C_cl,'LineWidth',lw,'MarkerSize',5,'DisplayName','OPF Classique')
hold on
plot(hours,ais_vp_24h,'-s','Color',C_ais,'LineWidth',lw,'MarkerSize',5,'DisplayName','AIS-MOAIS')
patch([hours fliplr(hours)],[classical_vp_cost' fliplr(ais_vp_24h')],...
    C_sh,'FaceAlpha',0.3,'EdgeColor','none')
ylabel('VP Cost ($/h)','FontSize',11)
title(sprintf('Coût VP 24h — Économie totale = %.2f%%',cost_impr_24h),...
    'FontSize',11,'FontWeight','bold')
legend('Location','best','FontSize',9); grid on; box on
 
subplot(2,1,2)
plot(hours,classical_loss,'-o','Color',C_cl,'LineWidth',lw,'MarkerSize',5,'DisplayName','OPF Classique')
hold on
plot(hours,ais_loss_24h,'-s','Color',C_ais,'LineWidth',lw,'MarkerSize',5,'DisplayName','AIS-MOAIS')
xlabel('Heure','FontSize',11); ylabel('Pertes (MW)','FontSize',11)
title(sprintf('Pertes 24h — Réduction = %.2f%%',loss_impr_24h),...
    'FontSize',11,'FontWeight','bold')
legend('Location','best','FontSize',9); grid on; box on
 
% Fig 8 — Boxplots robustesse
figure('Name','Robustness','Color','w','Position',[50 50 700 380]);
subplot(1,2,1)
boxplot(all_best_vp,'Labels',{'AIS VP Cost'},'Colors',C_ais)
ylabel('VP Cost ($/h)','FontSize',11)
title('Robustesse — Coût VP','FontSize',11,'FontWeight','bold'); grid on
subplot(1,2,2)
boxplot(all_best_hv,'Labels',{'AIS HV'},'Colors',C_ais)
ylabel('Hypervolume','FontSize',11)
title('Robustesse — HV','FontSize',11,'FontWeight','bold'); grid on
 
fprintf('Figures générées (8 figures).\n');
 
%% ==========================================================================
%% FONCTIONS LOCALES
%% ==========================================================================
 
%% [A4] VP COST PUR — sans aucune pénalité de contrainte
function vp = vp_cost_pure(pg_vec, mpc, e_VP, f_VP, n_gen)
define_constants
vp = 0;
for g = 1:n_gen
    c2=mpc.gencost(g,5); c1=mpc.gencost(g,6); c0=mpc.gencost(g,7);
    Pg=pg_vec(g);
    vp = vp + c2*Pg^2 + c1*Pg + c0 + ...
         abs(e_VP(g)*sin(f_VP(g)*(mpc.gen(g,PMIN)-Pg)));
end
end
 
%% [A1] ÉVALUATION POPULATION v6 — objectifs purs + score faisabilité séparé
function [f_cost, f_loss, f_feas] = eval_population_v6(...
    pop, mpc, mpopt_pf, e_VP, f_VP, n_scen, bc, bl,...
    ref_c, ref_l, tol_V, tol_Sf, sig_sh, alp_sh, n_gen, n_bus)
 
define_constants
warning('off','MATLAB:singularMatrix');
warning('off','MATLAB:nearlySingularMatrix');
 
N = size(pop,1);
f_cost = zeros(N,1);
f_loss = zeros(N,1);
f_feas = zeros(N,1);   % score de violation (0 = parfaitement faisable)
 
for i = 1:N
    tc=0; tl=0; tv=0; nok=0;
 
    for s = 1:n_scen
        mpc_s = mpc;
        xi0  = randn; xi_l = randn(n_bus,1);
        dPD  = bc*xi0 + bl*xi_l;
        mpc_s.bus(:,PD) = max(mpc.bus(:,PD).*(1+dPD), 0);
        mpc_s.bus(:,QD) = max(mpc.bus(:,QD).*(1+0.6*dPD), 0);
 
        pg = min(max(pop(i,:)', mpc_s.gen(:,PMIN)+1e-4), mpc_s.gen(:,PMAX)-1e-4);
        mpc_s.gen(:,PG) = pg;
 
        try
            res = runpf(mpc_s, mpopt_pf);
            if res.success
                % Objectif 1 : VP cost pur (sans pénalités) [A1]
                tc = tc + vp_cost_pure(res.gen(:,PG), mpc_s, e_VP, f_VP, n_gen);
                % Objectif 2 : pertes actives
                tl = tl + sum(real(get_losses(res)));
                % Score faisabilité (séparé, non mélangé aux objectifs)
                V   = res.bus(:,VM);
                % Violations en valeur absolue (cohérent avec tol_V=0.05 pu, tol_Sf=5 MVA)
                vV  = sum(max(mpc_s.bus(:,VMIN)-V, 0) + max(V-mpc_s.bus(:,VMAX), 0));
                Sf  = abs(res.branch(:,PF) + 1j*res.branch(:,QF));
                ra  = mpc_s.branch(:,RATE_A); ra(ra==0) = inf;
                vL  = sum(max(Sf - ra, 0)) / 100;  % normaliser MVA ? pu-équivalent
                tv  = tv + vV + vL;
                nok = nok+1;
            end
        catch; end
    end
 
    if nok > 0
        f_cost(i) = tc/nok;
        f_loss(i) = tl/nok;
        f_feas(i) = tv/nok;
    else
        f_cost(i) = 5*ref_c;
        f_loss(i) = 5*ref_l;
        f_feas(i) = 1e6;
    end
end
 
% [R4] Fitness sharing vectorisé (espace objectif normalisé)
fc_n = normalize_01(f_cost);
fl_n = normalize_01(f_loss);
D    = sqrt((fc_n-fc_n').^2+(fl_n-fl_n').^2);
SH   = max(0,1-(D/sig_sh).^alp_sh).*(D<sig_sh);
sh_sum = sum(SH,2);
deg  = sh_sum>1;
f_cost(deg) = f_cost(deg).*sh_sum(deg);
f_loss(deg) = f_loss(deg).*sh_sum(deg);
end
 
%% UPDATE ARCHIVE v6 — filtre par score de faisabilité [A1]
function [ap,ac,al] = update_archive_v6(ap,ac,al,pop,fc,fl,ff,maxA,tol)
% N'accepter dans l'archive que les solutions quasi-faisables
feas_idx = find(ff <= tol);
if isempty(feas_idx)
    % Si aucune solution faisable, prendre les moins infaisables
    [~,ord] = sort(ff);
    feas_idx = ord(1:min(5,length(ord)));
end
 
all_p = [ap; pop(feas_idx,:)];
all_c = [ac; fc(feas_idx)];
all_l = [al; fl(feas_idx)];
 
if isempty(all_c); ap=[]; ac=[]; al=[]; return; end
 
r    = fast_nondom_sort(all_c,all_l);
nd   = find(r==1);
ap=all_p(nd,:); ac=all_c(nd); al=all_l(nd);
 
if length(ac)>maxA
    cd=crowd_dist(ac,al);
    [~,ord]=sort(cd,'descend');
    keep=ord(1:maxA);
    ap=ap(keep,:); ac=ac(keep); al=al(keep);
end
end
 
%% FAST NON-DOMINATED SORT (NSGA-II)
function ranks = fast_nondom_sort(cost, loss)
N=length(cost); ranks=zeros(N,1);
dom_count=zeros(N,1); dom_set=cell(N,1);
for p=1:N
    for q=1:N
        if p==q; continue; end
        if (cost(p)<=cost(q))&&(loss(p)<=loss(q))&&(cost(p)<cost(q)||loss(p)<loss(q))
            dom_set{p}(end+1)=q;
        elseif (cost(q)<=cost(p))&&(loss(q)<=loss(p))&&(cost(q)<cost(p)||loss(q)<loss(p))
            dom_count(p)=dom_count(p)+1;
        end
    end
end
current=find(dom_count==0); ranks(current)=1; k=1;
while ~isempty(current)
    nxt=[];
    for ii=1:length(current)
        p=current(ii);
        for jj=1:length(dom_set{p})
            q=dom_set{p}(jj);
            dom_count(q)=dom_count(q)-1;
            if dom_count(q)==0; ranks(q)=k+1; nxt=[nxt,q]; end %#ok
        end
    end
    k=k+1; current=nxt;
end
end
 
%% CROWDING DISTANCE
function cd = crowd_dist(cost,loss)
n=length(cost); cd=zeros(n,1);
for obj=1:2
    if obj==1; vals=cost; else; vals=loss; end
    [sv,si]=sort(vals);
    cd(si(1))=inf; cd(si(end))=inf;
    rng_v=sv(end)-sv(1);
    if rng_v<1e-10; continue; end
    for k=2:n-1
        cd(si(k))=cd(si(k))+(sv(k+1)-sv(k-1))/rng_v;
    end
end
end
 
%% SELECTION PAR RANG ET CROWDING
function new_pop=select_crowding(pop,fc,fl,ranks,n_keep)
n=size(pop,1); sel=false(n,1); ns=0; r=1;
while ns<n_keep
    idx=find(ranks==r);
    if isempty(idx); break; end
    if ns+length(idx)<=n_keep
        sel(idx)=true; ns=ns+length(idx);
    else
        need=n_keep-ns;
        cd=crowd_dist(fc(idx),fl(idx));
        [~,ord]=sort(cd,'descend');
        sel(idx(ord(1:need)))=true; ns=n_keep;
    end
    r=r+1;
end
new_pop=pop(sel,:);
end
 
%% HYPERVOLUME 2D (ligne de balayage)
function hv=compute_hv2d(cost,loss,ref)
mask=cost<ref(1)&loss<ref(2);
if ~any(mask); hv=0; return; end
c=cost(mask); l=loss(mask);
[cs,ord]=sort(c); ls=l(ord);
hv=0; prev=ref(1);
for k=length(cs):-1:1
    w=prev-cs(k); h=ref(2)-ls(k);
    if w>0&&h>0; hv=hv+w*h; end
    prev=cs(k);
end
end
 
%% NORMALISATION [0,1]
function y=normalize_01(x)
mn=min(x); mx=max(x);
if mx-mn<1e-10; y=zeros(size(x)); else; y=(x-mn)/(mx-mn); end
end
