export 导出量化后的原图特征值和权重
1.configuration.json是../analysis的产物，保存了逐BUF的特征小数位，逐输出通道的权重和偏置小数位
2.parameters.py使用configuration.json默认向export/artifacts/导出6个文件：
    2.1.parameters.bin 按照配置量化并打包的权重、偏置和权重小数位
        2.1.1.由PC传给PS，PS写入内存
        2.1.2.
            低地址
                BUF1 权重
                BUF1 偏置
                BUF2 权重
                BUF2 偏置
                ……
                BUF65 权重
                BUF65 偏置
                ────────────
                BUF1 逐通道小数位数组
                BUF2 逐通道小数位数组
                ……
                BUF65 逐通道小数位数组
            高地址
    2.2.addresses.mem PL直接访问的权重、偏置和逐通道小数位数组地址ROM
        2.2.1.BUF0-65一个一行，共66行
        2.2.2.每行96位
            [95:64]          [63:32]          [31:0]
            权重起始地址      偏置起始地址      逐通道小数位数组起始地址
    2.3.fraction_bits PL直接访问的特征值小数位ROM
        2.3.1.BUF0-65一个一行，共66行
        2.3.2.每行是 8 位、两位十六进制数，直接表示小数位数
    2.4.parameter.tsv和feature.tsv，人工查看的量化策略可视化
3.schema.py和scheme.py AI生成的辅助函数