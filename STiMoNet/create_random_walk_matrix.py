import numpy as np
import pandas as pd
from tqdm import tqdm
import os
import warnings
from sklearn.preprocessing import MinMaxScaler

def create_ligand_receptor_matrix(l_r_file_path,gene_expression_path):
    directory = os.path.dirname(gene_expression_path)
    if os.path.exists(directory+"//L_r_matrix.csv"):
        matrix = pd.read_csv(directory+"//L_r_matrix.csv")
        matrix = matrix.loc[:, ~matrix.columns.str.contains("Unname")]
        print("L_R_File already exists, read directly!!!!!!")
        return matrix
    else:
        l_r_file = pd.read_table(l_r_file_path,sep="\t")
        if gene_expression_path.endswith('.tsv'):
            gene_expression = pd.read_csv(gene_expression_path,sep="\t")
            gene_expression = gene_expression.loc[:, ~gene_expression.columns.str.contains("Unname")]
        elif gene_expression_path.endswith('.csv'):
            gene_expression = pd.read_csv(gene_expression_path, sep=",",index_col=0)
            gene_expression = gene_expression.loc[:, ~gene_expression.columns.str.contains("Unname")]
        else:
            raise ValueError("Unsupported file format. Only .tsv and .csv files are supported.")
        columns = list(gene_expression.columns)
        matrix = np.zeros([len(columns),len(columns)])
        matrix = pd.DataFrame(matrix)
        matrix.columns,matrix.index = columns,columns
        lr_pair = list(l_r_file["lr_pair"])
        for i in tqdm(range(len(columns)),desc="create_l_r_matrix"):
            for j in range(len(columns)):
                pairs = str(columns[i]) + "_" + str(columns[j])
                if pairs in lr_pair:
                    value = 1
                    matrix.loc[columns[j], columns[i]] = matrix.loc[columns[i], columns[j]] = value
        matrix_csv = pd.DataFrame(matrix)
        matrix_csv.to_csv(directory+"//L_r_matrix.csv")
        return matrix

def dataframe_to_triples(df):
    triples = []
    for row_name in tqdm(df.index,desc="create gene tf list"):
        for col_name in df.columns:
            value = df.loc[row_name, col_name]
            if value:
                triples.append((row_name, col_name, value))
    triples_df = pd.DataFrame(triples, columns=['TF', 'target', 'importance'])
    return triples_df
def create_gene_tf_matrix_and_spot_tf(gene_expression_path,tf_gene_weight_path):
    directory = os.path.dirname(gene_expression_path)
    if os.path.exists(directory + "//spot_tf.csv"):
        spot_tf = pd.read_csv(directory + "//spot_tf.csv")
        spot_tf = spot_tf.loc[:, ~spot_tf.columns.str.contains("Unname")]
        gene_tf_matrix = pd.read_csv(directory + "//gene_tf_matrix.csv")
        gene_tf_matrix = gene_tf_matrix.loc[:, ~gene_tf_matrix.columns.str.contains("Unname")]
        print("spot_tf_File already exists, read directly!!!!!!")
        return gene_tf_matrix,spot_tf
    else:
        if gene_expression_path.endswith('.tsv'):
            gene_expression = pd.read_csv(gene_expression_path, sep="\t")
            gene_expression = gene_expression.loc[:, ~gene_expression.columns.str.contains("Unname")]
        elif gene_expression_path.endswith('.csv'):
            gene_expression = pd.read_csv(gene_expression_path, sep=",",index_col=0)
            gene_expression = gene_expression.loc[:, ~gene_expression.columns.str.contains("Unname")]
        else:
            raise ValueError("Unsupported file format. Only .tsv and .csv files are supported.")

        if tf_gene_weight_path.endswith('.tsv'):
            tf_gene_weight_matrix = pd.read_csv(tf_gene_weight_path,sep="\t",index_col=0)
            tf_name = list(tf_gene_weight_matrix.index)
            gene_name = gene_expression.columns
            filter_tf_name = []
            for i in tf_name:
                if i in gene_name:
                    filter_tf_name.append(i)
            new_tf_gene_weight_matrix = tf_gene_weight_matrix.loc[filter_tf_name]
            tf_gene_weight = dataframe_to_triples(new_tf_gene_weight_matrix)
            tf_gene_weight.to_csv(directory + '//filter_gene_tf.csv')
        elif tf_gene_weight_path.endswith('.csv'):
            tf_gene_weight_matrix = pd.read_csv(tf_gene_weight_path, sep=",",index_col=0)
            tf_name = list(tf_gene_weight_matrix.index)
            gene_name = list(gene_expression.columns)
            filter_tf_name = []
            for i in tf_name:
                if i in gene_name:
                    filter_tf_name.append(i)
            new_tf_gene_weight_matrix = tf_gene_weight_matrix.loc[filter_tf_name]
            tf_gene_weight = dataframe_to_triples(new_tf_gene_weight_matrix)
            tf_gene_weight.to_csv(directory + '//filter_gene_tf.csv')
        else:
            raise ValueError("Unsupported file format. Only .tsv and .csv files are supported.")
        gene_name = gene_expression.columns
        tf_name = sorted(set(tf_gene_weight["TF"]))
        tf_new_name = []
        for i in tf_name:
            if i in gene_name:
                tf_new_name.append(i)
        gene_tf_matrix = np.zeros((len(gene_name),len(tf_new_name)),dtype=float)
        gene_tf_matrix = pd.DataFrame(gene_tf_matrix)
        gene_tf_matrix.index = gene_name
        gene_tf_matrix.columns = tf_new_name

        for i in tqdm(range(len(tf_gene_weight)),desc="create_spot_tf_matrix"):
            column = tf_gene_weight['TF'][i]
            index = tf_gene_weight['target'][i]
            value = tf_gene_weight['importance'][i]
            if index in gene_tf_matrix.index and column in gene_tf_matrix.columns:
                gene_tf_matrix.loc[index, column] = value
        gene_tf_matrix.to_csv(directory + "//gene_tf_matrix.csv")
        spot_tf = pd.DataFrame(np.dot(np.array(gene_expression),gene_tf_matrix))
        spot_tf.columns = gene_tf_matrix.columns
        spot_tf.to_csv(directory+"//spot_tf.csv")
        return gene_tf_matrix,spot_tf

def create_spot_pathway_matrix(gene_count_file, pathway_file,spacies):
    import rpy2.robjects as robjects
    from rpy2.robjects import numpy2ri, default_converter
    from rpy2.robjects.conversion import localconverter
    from rpy2.robjects.packages import importr
    importr("GSVA")
    importr("stringr")
    r_script = """
        run_gsva <- function(gene_count_file, pathway_file,spacies) {
            # 读取基因计数文件和通路文件
            if (endsWith(gene_count_file,".csv")){
                data_df <- as.matrix(read.table(gene_count_file, sep = ',', header = TRUE,row.names=1))
                }else{
                data_df <- as.matrix(read.table(gene_count_file, sep = '\t', header = TRUE,row.names=1))
                }
            data_df <- t(data_df)
            data_df <- as.matrix(data_df)
            pathway_sets <- read.table(pathway_file, header = TRUE, sep = '\t')
            term <- pathway_sets$pathway_ID
            gene <- pathway_sets$geneset
            count <- pathway_sets$gene_number
            if (spacies == "mouse"){
                gene <- stringr::str_to_title(gene)
                }    
            # 创建一个空列表来存储通路
            pathways <- list()   
            # 循环将通路名称与基因集对应
            for (i in 1:length(term)) {
                gene_list <- unlist(strsplit(gene[i], ';')) # 将基因分割开
                pathways[[term[i]]] <- gene_list # 写入该行对应的通路文件中
            }    
            # 运行ssGSEA分析
            if ("ssgseaParam" %in% getNamespaceExports("GSVA")) {
                result <- GSVA::gsva(GSVA::ssgseaParam(data_df, pathways))
            } else {
                result <- GSVA::gsva(data_df, pathways, method = "ssgsea")
            }
            return(result)

        }
    """
    robjects.r(r_script)
    result = robjects.r.run_gsva(gene_count_file, pathway_file,spacies)
    with localconverter(default_converter + numpy2ri.converter):
        result_df = robjects.conversion.rpy2py(result)
    result_df = pd.DataFrame(result_df)
    scaler = MinMaxScaler()
    result_df_normalized = pd.DataFrame(scaler.fit_transform(result_df),columns=result_df.columns)
    return result_df_normalized
def create_rw_matrix(l_r_file_path,gene_expression_path,tf_gene_weight_path,pathway_file_path,spacies):
    gene_gene_l_r_matrix = create_ligand_receptor_matrix(l_r_file_path,gene_expression_path)
    gene_tf_matrix,spot_tf = create_gene_tf_matrix_and_spot_tf(gene_expression_path,tf_gene_weight_path)
    spot_pathway = create_spot_pathway_matrix(gene_expression_path,pathway_file_path,spacies)
    if gene_expression_path.endswith('.tsv'):
        gene_expression = pd.read_csv(gene_expression_path, sep="\t")
        gene_expression = gene_expression.loc[:, ~gene_expression.columns.str.contains("Unname")]
    elif gene_expression_path.endswith('.csv'):
        gene_expression = pd.read_csv(gene_expression_path, sep=",",index_col=0)
        gene_expression = gene_expression.loc[:, ~gene_expression.columns.str.contains("Unname")]
    else:
        raise ValueError("Unsupported file format. Only .tsv and .csv files are supported.")
    spot_number,gene_number = gene_expression.shape
    _,tf_number = spot_tf.shape
    pathway_number,_ = spot_pathway.shape
    T1 = np.array(gene_gene_l_r_matrix)
    T2 = np.array(gene_tf_matrix)
    T13 = np.array(gene_expression)
    T14 = np.array(spot_tf)
    T12 = np.array(spot_pathway)
    T4 = T13.T
    T5 = T2.T
    T8 = T14.T
    T15 = T12.T
    T3 = np.zeros([gene_number,pathway_number])
    T9 = T3.T
    T6 = np.zeros([tf_number,tf_number])
    T7 = np.zeros([tf_number,pathway_number])
    T10 = T7.T
    T11 = np.zeros([pathway_number,pathway_number])
    T16 = np.zeros([spot_number,spot_number])
    result1 = np.block([[T4, T2, T3, T1]])
    result2 = np.block([[T8, T6, T7, T5]])
    result3 = np.block([[T12, T10, T11, T9]])
    result4 = np.block([[T16, T14, T15, T13]])
    random_walk_matrix = np.block([[result4],[result2],[result3],[result1]])
    random_walk_matrix = pd.DataFrame(random_walk_matrix)
    seed_number = spot_number
    return random_walk_matrix,gene_expression,gene_gene_l_r_matrix,seed_number
