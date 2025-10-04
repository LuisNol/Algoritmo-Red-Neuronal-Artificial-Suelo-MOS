# ==============================
# LIBRERÍAS
# ==============================
library(sp)
library(raster)
library(sf)
library(rpart)   # Árboles de decisión

# ==============================
# RUTA PRINCIPAL
# ==============================
ruta_principal <- "D:/TESIS_2025/GEE_IMAGENES_SATELITALES/Datos_prediccion_suelo_MOS/Satelite/Sentinel2/Descargas_Sentinel2_11/Bandas_11"

# ==============================
# LISTA DE CARPETAS DE ESCENAS
# ==============================
carpetas_escenas <- list.dirs(ruta_principal, recursive = FALSE)

# ==============================
# Lista global para todas las métricas
# ==============================
tabla_global <- data.frame()

# ==============================
# BUCLE SOBRE CADA ESCENA
# ==============================
for (carpeta in carpetas_escenas) {
  
  message("🔎 Procesando carpeta: ", carpeta)
  setwd(carpeta)
  
  # ------------------------------
  # 1) Buscar CSV dentro de la carpeta
  # ------------------------------
  lista_csv <- list.files(path = getwd(), pattern = ".*.csv$", full.names = TRUE)
  if (length(lista_csv) == 0) {
    message("⚠️ No se encontró CSV en ", carpeta)
    next
  }
  
  dav <- read.csv(lista_csv[1], sep = ",")
  
  # ------------------------------
  # 2) Extraer coordenadas
  # ------------------------------
  n_max <- ncol(dav) - 1
  n_min <- ncol(dav) - 2
  xyz = dav[n_min:n_max]
  names(xyz) = c("ESTE", "NORTE")
  
  # ------------------------------
  # 3) Variable de suelo
  # ------------------------------
  datos_Suelo = dav[2]
  name_suelo = names(datos_Suelo)
  
  # ------------------------------
  # 4) Bandas seleccionadas (tif)
  # ------------------------------
  ubicacion_seleccion = file.path(getwd(), "Bandas_Select")
  texto_select <- list.files(path = ubicacion_seleccion, pattern = "*.tif")
  partes_sin_extension <- sub("\\.tif", "", texto_select)
  
  for (banda in partes_sin_extension) {
    assign(banda, dav[[banda]])
  }
  
  # ------------------------------
  # 5) Inicializar métricas
  # ------------------------------
  lista_R2 = numeric(length(name_suelo))
  lista_MAE = numeric(length(name_suelo))
  lista_RMSE = numeric(length(name_suelo))
  
  # ------------------------------
  # 6) Modelo DT por cada variable de suelo
  # ------------------------------
  for (i in 1:length(name_suelo)) {
    
    suelo = name_suelo[i]
    dato_suelo = datos_Suelo[[suelo]]
    
    df_suelo <- data.frame(dato_suelo)
    for (banda in partes_sin_extension) {
      df_suelo[[banda]] <- dav[[banda]]
    }
    
    # Árbol de decisión
    set.seed(123)
    dt_model <- rpart(dato_suelo ~ ., data = df_suelo, method = "anova",
                      control = rpart.control(cp = 0.001, minsplit = 10))
    
    # Predicciones
    pred_final <- predict(dt_model, df_suelo)
    
    # Métricas
    mae_final = mean(abs(dato_suelo - pred_final))
    rmse_final = sqrt(mean((dato_suelo - pred_final)^2))
    R2_final = 1 - sum((dato_suelo - pred_final)^2)/sum((dato_suelo - mean(dato_suelo))^2)
    
    lista_R2[i] = R2_final
    lista_MAE[i] = mae_final
    lista_RMSE[i] = rmse_final
    
    message(paste0("Escena: ", basename(carpeta), 
                   " | Suelo: ", suelo, 
                   " | R²: ", round(R2_final,3),
                   " | MAE: ", round(mae_final,3),
                   " | RMSE: ", round(rmse_final,3)))
    
    # Residuales y shapefile
    lista_residuales = dato_suelo - pred_final
    xy_residuales = data.frame(xyz[1:length(lista_residuales), ], lista_residuales)
    
    coordinates(xy_residuales) <- ~ESTE + NORTE
    proj4string(xy_residuales) = CRS("+init=epsg:32718")
    xy_residuales_sf = st_as_sf(xy_residuales)
    
    carpeta_shp = file.path(getwd(), "SHP")
    if (!dir.exists(carpeta_shp)) dir.create(carpeta_shp)
    st_write(xy_residuales_sf, paste0(carpeta_shp,"/SHP_Residuales_",suelo,"_DT.shp"), delete_layer=TRUE)
    
    # Guardar árbol en archivo RData
    carpeta_Prediccion = file.path(getwd(), "Prediccion")
    if (!dir.exists(carpeta_Prediccion)) dir.create(carpeta_Prediccion)
    save(dt_model, file = paste0(carpeta_Prediccion,"/Modelo_DT_",suelo,".RData"))
    
    # Exportar reglas del árbol en texto
    sink(paste0(carpeta_Prediccion,"/Reglas_DT_",suelo,".txt"))
    print(dt_model)
    sink()
    
    # Agregar a tabla global
    tabla_global <- rbind(tabla_global,
                          data.frame(Escena = basename(carpeta),
                                     Suelo = suelo,
                                     R2 = R2_final,
                                     MAE = mae_final,
                                     RMSE = rmse_final))
  }
  
  # Guardar tabla resumen por escena
  DF_R2 = data.frame("Variable suelo" = name_suelo,
                     "R2 Ajustado" = lista_R2,
                     "MAE" = lista_MAE,
                     "RMSE" = lista_RMSE)
  
  carpeta_Prediccion = file.path(getwd(), "Prediccion")
  if (!dir.exists(carpeta_Prediccion)) dir.create(carpeta_Prediccion)
  write.csv(DF_R2, paste0(carpeta_Prediccion,"/Tabla_DT_metricas.csv"))
}

# Guardar tabla global
write.csv(tabla_global, file = file.path(ruta_principal, "Tabla_global_metricas_DT.csv"), row.names = FALSE)
message("✅ Archivo global de métricas DT generado en: ", file.path(ruta_principal, "Tabla_global_metricas_DT.csv"))