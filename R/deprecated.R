# 舊名稱（0.5.0 起不建議使用，下一版移除）。lumos 是中間層，不匯出上層套件的名稱：同時載入時會互相遮蔽。
# 每次呼叫舊名稱都發 .Deprecated() 警告，再呼叫對應的 lumos_* 函數，結果不變。
# R6 物件的 classname 仍是舊字串（上層套件有 S3 方法依它分派），改名另外處理

# 新函數在呼叫時才查（這個檔先於 torch_post.R 載入）
lumos_deprecated_alias <- function(new_name) {
  force(new_name)
  function(...) {
    .Deprecated(new_name, package = "lumos")
    get(new_name, envir = asNamespace("lumos"), inherits = FALSE)(...)
  }
}

jaba_laplace_normal <- lumos_deprecated_alias("lumos_laplace_normal")
jaba_signed_mixture <- lumos_deprecated_alias("lumos_signed_mixture")
jaba_latent_marginal <- lumos_deprecated_alias("lumos_latent_marginal")
jaba_outer_marginal <- lumos_deprecated_alias("lumos_outer_marginal")
jaba_posterior <- lumos_deprecated_alias("lumos_posterior")
jaba_dpost <- lumos_deprecated_alias("lumos_dpost")
jaba_ppost <- lumos_deprecated_alias("lumos_ppost")
jaba_qpost <- lumos_deprecated_alias("lumos_qpost")
jaba_rpost <- lumos_deprecated_alias("lumos_rpost")
