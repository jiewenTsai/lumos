# exp-advb：lumos 這一側

2026-12-18 開，配合 `repos/jaba.torch/exp-advb`（需求清單與 R 原型在那裡）。這個資料夾不進套件。目前只有這份說明，還沒有程式。

## lumos 要提供的

1. 一份重播步驟給所有的塊用。現在的 `lumos_unit_marginal()` 每塊各錄一份，資料存成常數。新的介面把資料當輸入：`lumos_tape()` 本來就接受多個輸入，要確認的是同一份重播步驟能不能吃不同單位數的塊（最後一塊通常比較小）
2. 目標函數的家族：節點表 z [M, K, d]、logw [M, K]、wm [M]，embedding 是解的或學的。現在的 `lumos_um.cpp` 只有 M = 1 與解的
3. 擬合之後的量：同一份重播步驟換節點數（求積檢查）、對參數的二階導數（標準誤）、每個單位的眾數與尺度（報告）
4. ψ 層的逐列 Hessian 與兩道檢查，沿用 `lumos_um.cpp` 的 `rows_hess`
5. 逐塊串流與多執行緒，沿用現有的做法
6. 給抽樣後端用的接口：每個單位的 log 聯合密度與對潛在變項的梯度，整塊一起算。batched-MALA 的 lumos 部分由另一個代理提供，進來之後再對接
7. GPU：資料當輸入之後，塊可以放到裝置上

## 可以沿用的

`src/lumos_tape.cpp`（錄製與重播）、`src/lumos_um.cpp` 的 `solve_mode`、`fixed_nodes`、`rows_setup`、`rows_hess`、`derive_rows`，以及多執行緒的迴圈。

## 順序

R 原型的數值確認之後才寫 C++。先做第 1 項的可行性檢查，因為它決定整個介面。

## 第 1 項的可行性檢查（2026-12-18，子代理，lumos 0.5.15）

結論：可行，不用改 C++。引擎的 `lj` 以 (a, b, u, y) 當輸入錄一次（n 100、S 5，14 個運算、2 個常數），在六組不同的 n 與 S 重播，值與一到三階導數和 R torch 的最大差都是 0。資料是輸入，重播步驟保留的記憶體不隨 N 成長。

風險：重播步驟把非張量的引數原樣記下（`src/lumos_tape.cpp:158-160`），沒有符號化的形狀。`lj` 裡只要在 R 讀了 `u$shape` 再拿去用，n 或 S 就被寫死。多數寫法重播時會報形狀錯誤。兩種不報錯、直接算錯：`$sum(dim = 2) / S` 與 `logsumexp(dim = 2) - log(S)`。

對策（由小到大）：

1. 錄完再用另一組 (n′, S′) 比一次值與梯度，純 R 約 10 到 15 行。上面所有壞法都抓得到。建議做
2. 每個不同形狀一份重播步驟，當驗證不過時的退路
3. 在 C++ 把尺寸記成符號。不建議：估計 100 到 150 行，而且 `/ S` 這類變成浮點數的接不到

只錄 `lj`。引擎的 `advb_chunk()` 有 `reshape(c(n, M, K))`，要留在重播步驟外面。

沒有驗證：C++ 端直接呼叫、逐列 Hessian 的切圖模式、多執行緒、GPU、float32、有遺漏值遮罩或分組索引的 `lj`。

測試程式與輸出已複製到 `exp-advb/tapechk/`。

## 一份重播步驟、資料當輸入的 C++ 版（2026-12-18，在副本裡，未進 repo）

`um_data.patch`：對 HEAD f19a662 的修改，約 110 行。在暫存區的副本編譯並裝到獨立的 library，repo 的 `src/`、`R/` 沒有動。

- `src/lumos_um.cpp`：`Comp` 多一個 `dat`（這一塊的資料，是整份資料的 view）。所有重播的呼叫在 (p, psi, u) 後面接上 `dat`。新的 `core_um_new_data()`：一份重播步驟給所有的塊，節點表 [1, d, Q] 用廣播，不逐塊複製
- `src/lumos_func.cpp`、`src/lumos_stub.cpp`：`lumos_um_new_data` 的包裝與註冊
- `R/torch_um.R`：`lumos_unit_marginal_data(lj, data, nodes, logw, p, psi, chunk, extra, threads, rows)`，沒有匯出。錄一次（n 6、Q 3），再在 (n 4、Q 5) 與 (n 5、Q 1) 兩組形狀上比值與梯度，不同就報錯

原有的 `lumos_unit_marginal()` 不受影響（`dat` 是空的時候行為相同）。原有的測試還沒有在副本上重跑。

每塊仍然留住的東西：上一次的眾數 [n, d]、求解時的參數副本、以及用逐列算法時的列索引（`rows_cell`、`rows_col`、`rows_jac`，大小是 n × Q × 每單位的列數）。列索引是隨 N 成長的，因為它由梯度是否為零決定，可能跟資料有關（遺漏值），不能直接各塊共用。

還沒有：M 組節點（ELBO、IWAE）、學的 embedding、混合在資料當輸入時的寫法。

## 第二版：目標函數的家族與學的 embedding（2026-12-18，副本 lumos13，library lib40）

`um_data_v2.patch`：對 HEAD f19a662 的完整修改（包含第一版）。新增：

- `wm`：Q 個節點分成 M 組，組內 logsumexp、組間用 `wm` 加權。K = 1 是 ELBO，其餘是重要性加權的目標。多組時不用逐列算法，走一般算法
- `core_um_learned()` 與模式 `"learned"`：每個單位的中心 m [N, d] 與尺度 s [N, d, d] 是參數，不解眾數。回傳 f、df/dp、df/dm、df/ds，逐塊、多執行緒

第一版的 library（lib39）沒有動，因為有別的行程在用。

錄製檢查的加強（對抗審查 C3）：比對用尾端的單位，再對整份資料逐塊比一次值。看資料內容分支的函數會在這裡被擋下。

## 第三版：每個潛在類別一份重播步驟（2026-12-19，副本 lumos14，library lib41）

`um_data_v3_classes.patch`：對第二版（lumos13）的修改，57 行，原始碼在 `src_v3/`。`lumos_unit_marginal_data(lj, ...)` 的 `lj` 可以是函數的 list，一個類別一個。每個類別各自解眾數、各自求積，再對類別 logsumexp。C++ 核心的 `Chunk.comps` 本來就支援多個成分，這一版只把資料版的入口接上。學的 embedding 不支援多個類別。

## 第四版：每個單位各自的節點，遮罩下共用列索引（2026-12-19，副本 lumos16，library lib43）

`um_data_v4_unit_nodes_rows.patch`：對第三版（lumos14）的修改，17 行，原始碼在 `src_v4/`。

- 節點可以是 [N, d, Q]、權重 [N, Q]：每個單位各自的節點。每塊取自己那一段的 view。[d, Q] 與 [Q] 的行為不變
- 逐列算法的格子編號：被遮掉的元素導數是 0，以前編號記成 0，所以編號跟著資料變，各塊比不出相同，每塊各存一份。現在張量排成 [單位, 節點, ...] 而且其餘元素都在自己位置的格子時，全部用位置的格子。N 60000、每人 10% 遺漏：每人留住 5.66 KB 降到 2.03 KB，和完整資料相同，目標值不變

上面第一版寫的「列索引隨 N 成長」因此只剩一種情形：設計矩陣本身是資料（例如評分者的 one-hot）。

在 lib43 上：lumos 既有測試通過 928、失敗 0、略過 1。jaba.torch 的 exp-advb 檢查 16 個檔 129 項全過。

還沒有修的（第二次審查，缺陷 4）：鑑別度極大（800 以上）時解眾數停得太早，邊際值差 3%。推測是 `solve_mode` 的絕對步長門檻 1e-3，沒有查證。

## 第五版：平移的節點，只存每個單位的平移（2026-12-19，副本 lumos17，library lib44）

`um_data_v5_shift.patch`：對第四版（lumos16）的修改，155 行，原始碼在 `src_v5/`。

- `lumos_unit_marginal_data(..., shift = NULL)`：`shift` 是 [N, d] 時，`nodes` [d, Q] 是 (0, 1) 裡的一個點集（Halton），每個單位把它平移自己的 `shift`（取小數部分），再轉成常態節點。`logw` [Q] 加上負的常態對數密度當權重
- 一塊的節點在算那一塊時才產生，算完丟掉（`ChunkNodes`）。每個單位只留 d 個數，不留 N × Q × d 的節點
- `shift` 是 NULL 時行為和第四版相同

在 lib44 上：lumos 既有測試通過 928、失敗 0、略過 1。jaba.torch 的 exp-advb 檢查 21 個檔 150 項全過（實驗記錄 TE297）。

## 第六版：ψ 的 Hessian 先對節點加總（2026-12-19，副本 lumos18，library lib45）

`um_data_v6_rows_sum_nodes.patch`：對第五版（lumos17）的修改，只動 `src/lumos_um.cpp`，原始碼在 `src_v6/`。

- `rows_hess()`：帶 ψ 的張量在展開到節點之前，它的 ψ 欄位與導數不隨節點變。所以兩兩累加之前，先把權重用 `index_add` 加總到展開前的元素。每列碰到 m 個 ψ 時，原本是 m × m 次、每次 n × Q × 列數 個元素的累加，現在每次少 Q 倍
- 條件：所有帶 ψ 的張量展開的方式相同（`rows_red`）。不符合時走原本的寫法。環境變數 `LUMOS_UM_NO_RED` 可以關掉
- 另外加了分段計時，環境變數 `LUMOS_UM_TIME` 設了才印。搬進 lumos 原始碼之前要拿掉
- 模式 c（每列 3 個 ψ，每人 36 列）N 2000 單執行緒：一次求值 2.90 秒降到 1.39 秒，整體 128.4 秒降到 72.8 秒。模式 a 一次求值 0.86 降到 0.71 秒（jaba.torch 實驗記錄 TE303）

在 lib45 上：lumos 既有測試通過 928、失敗 0、略過 1。jaba.torch 的 exp-advb 檢查 21 個檔 150 項全過。

## 第七版：外層參數的 Hessian，節點固定、逐列（2026-12-19，副本 lumos20，library lib47）

`um_data_v7_hess_fixed.patch`：對第六版（lumos18）的修改，183 行，動 `src/lumos_um.cpp` 與 `R/torch_um.R`，原始碼在 `src_v7/`。

- 新模式 `"hess_fixed"`（C++ 的模式 7）：p 的 Hessian，節點固定在眾數再走一步 Newton 的位置，用 ψ 層同一套逐列算法。原本的 `"hess"`（模式 6，每個參數一趟反向傳播）不變
- 做法：重播時切點換成 p（`TapeCut::i_par = 0`）。`rows_setup()`、`rows_hess()`、`fixed_hess()` 多一個引數 `ip`，預設 1（ψ），行為不變
- 帶 p 的張量可以是 p 的非線性函數（例如取指數）。索引只在當下的 p 有效，所以每次呼叫重建，不存在 `Comp` 裡。另外加上 Σ_r ∂F/∂h_r · ∂²h_r/∂p²，這段的圖不含單位與節點，一個參數一趟也很便宜
- 檢查：第一個來的塊取 4 個單位，和節點固定、一個參數一趟的 Hessian 比，門檻 1e-8。結果記在 `RowsPool::outer`，各塊共用。不過或做不到（多個類別、多組節點、少於 2 個節點、帶 p 的張量形狀不同、非逐元素的運算）就退回模式 6
- 沒有「節點固定對一般算法」的門檻。節點少時兩者差很多（2 維 K 64 標準誤差到 14%），要不要用由呼叫端決定
- 只支援 `lumos_unit_marginal_data()` 建的邊際（資料當輸入）
- 量測（jaba.torch 實驗記錄 TE309）：4 維 2PL、40 個參數、K 512、6 執行緒，N 1000 從 8.07 秒降到 0.91 秒，N 4000 從 32.61 降到 4.54 秒。標準誤對 K 4096 參考的最大差 0.54%（一般算法 0.45%）
- 還帶著第六版的計時程式，搬進原始碼前要拿掉

## 第八版：逐列 Hessian 收不同形狀的張量（2026-12-19，副本 lumos21，library lib48）

`um_data_v8_hess_fixed_shapes.patch`：對第七版（lumos20）的修改，117 行，只動 `src/lumos_um.cpp`，原始碼在 `src_v8/`。

- 帶 p 的張量以元素最多的形狀當主要形狀，走原本的逐列寫法。其他形狀的張量（`rows_odd`，例如乘在 θ 上的尺度或相關）：它帶的每個參數做一趟反向傳播，得到它和所有張量的成對二階導數。對任何形狀都精確，這種參數通常很少
- 只在 `ip == 0`（外層參數）。ψ 的路徑遇到不同形狀仍然不用逐列算法
- 修正第七版的曲率項：∂F/∂h 改成經由展開後的張量取，再加總回 h 的元素。直接對 h 取導數時，如果一個 h 是由另一個 h 算出來的（例如 r 與 sqrt(1 − r²)），會重複計算。第七版因為形狀檢查擋住了這種模式，沒有出錯的機會，內建比對在第八版第一次編譯時抓到
- 五個基準模式（全部參數放外層）都用得上，內建比對 1e-16 到 4e-15（jaba.torch 實驗記錄 TE311）

在 lib48 上：lumos 既有測試通過 928、失敗 0、略過 1。jaba.torch 的 exp-advb 檢查 22 個檔 158 項全過。

## 第九版：逐列 Hessian 在導數很小的元素上不再放棄（2026-12-19，副本 lumos22，library lib49）

`um_data_v9_hess_fixed_weak.patch`：對第八版（lumos21）的修改，74 行，只動 `src/lumos_um.cpp`，原始碼在 `src_v9/`。

- `rows_setup()`：導數比同一個張量裡最大的小 1e-4 倍以上的元素算「弱」。這種導數是相消剩下的（例如尾端的 y − sigmoid(eta)），比值沒有有效位數。弱的元素比值不過不算失敗，改用位置判定。張量不是排成 [單位, 節點, ...] 時照舊放棄
- `hess_p_rows()`：索引建不出來不再記成永久不可用（索引只對這一次的 p 成立，下一個 p 可能就建得出來）。內建比對沒過仍然記成永久不可用
- 模式 7（`"hess_fixed"`）多回傳一個張量：用了節點固定算法的塊數、總塊數
- 起因：6 維 IWVI 的估計值離 MLE 32 SE，在那一點算 Hessian 時整個退回一般算法，之後在 MLE 上也不再嘗試（jaba.torch 實驗記錄 TE315）

在 lib49 上：lumos 既有測試通過 928、失敗 0、略過 1。jaba.torch 的 exp-advb 檢查 22 個檔 160 項全過。


## 第十版：重尾提案縮放、極端鑑別度收斂、執行緒安全與 Batched MALA 對接（2026-12-20，副本 lumos23，library lib_advb2）

`um_data_cumulative_lumos23.patch`：對 HEAD f19a662 的完整累積修改（903 行，涵蓋第一至第十版）。本版新增與修正：

- `shift_scale`（`lumos_unit_marginal_data(..., shift_scale = 1.0)`、`lumos_um_new_data` 引數從 9 改為 10）：平移 Halton 轉成標準常態節點後乘上純量 `shift_scale`，並同步把權重改為對應該縮放常態的負對數密度（預設由 `exp-advb` 傳入 `1.3`，消除 4–6 維二元模式的重要性權重重尾問題，純 MADL）
- `solve_mode()` 收斂強化：絕對梯度門檻改 `1e-6`、加入 Newton decrement `< 1e-8` 判準、線搜尋折半由 12 次提高到 30 次、最大步數 80（修補第二次審查缺陷 4：鑑別度 `a = 1500` 時 R 與 C++ 邊際值相對差由 `3.32e-2` 降至 `3.12e-10`）
- `rows_setup()` 弱導數多數防線：僅當超過半數元素具備強導數（`n_known * 2 >= n_ok`）時才允許弱元素依位置補齊，防止全零張量誤判
- 執行緒安全與防禦：`hess_p_rows()` 的 4 單位一次檢驗改以 `std::mutex` double-checked locking 保護，且 4 單位內建檢查建不出索引時不再永久鎖死 `pool->outer`；`core_um_new_data()` 對輸入資料與節點張量 `.detach()` 並檢查 `n_unit >= 1`、`chunk >= 1`、`shift_scale > 0`；工作執行緒加 `catch (...)`；`at::set_num_threads` 在執行緒外保存並還原
- `R/torch_um.R`：錄製檢驗前後保存並還原全域 Torch RNG 狀態，修正 `n_unit <= 4` 形狀檢查與 NaN 防護
- 另從 `origin/feat/batched-mala` 無衝突合入 `R/torch_mcmc.R`、`NAMESPACE` 與 `tests/testthat/test-batched-mcmc.R`，供 `exp-advb/R/mala.R` 外層抽樣呼叫

在 `work20261220/lib_advb2` 上：lumos 測試（11 檔，含 `test-batched-mcmc.R`）通過 949、失敗 0、錯誤 0、略過 1。jaba.torch 的 exp-advb 回歸（24 個檔，含 `check_audit_fixes` 與 `check_mala`）172 項全過、0 項失敗（實驗記錄 TE317–TE319）。
