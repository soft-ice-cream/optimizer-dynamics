# Local cleanup manifest

Generated before cleanup. The listed fit records, eight checkpoints, external CIFAR-10 files, temporary state file, and stop2 intermediate scripts are present in the public archive or explicitly classified as disposable. Fourteen additional states32 checkpoints are not listed and will be retained locally because their upload is still incomplete.

| Path | Bytes | SHA-256 | Action |
|---|---:|---|---|
| `phase6/clean16_integrity_before.json` | 967 | `7AC94FEFEF3ACD186D9E1343F610DCD39010653CAF0D102C4E44D007A11F721F` | delete after remote verification |
| `phase6/data/cifar-10-batches-py/batches.meta` | 158 | `F962466EF690D46B226450FB9AADC74BA4BC64A76AA526B5827FE4BC5C7125CB` | delete after remote verification |
| `phase6/data/cifar-10-batches-py/data_batch_1` | 31035704 | `54636561A3CE25BD3E19253C6B0D8538147B0AE398331AC4A2D86C6D987368CD` | delete after remote verification |
| `phase6/data/cifar-10-batches-py/data_batch_2` | 31035320 | `766B2CEF9FBC745CF056B3152224F7CF77163B330EA9A15F9392BEB8B89BC5A8` | delete after remote verification |
| `phase6/data/cifar-10-batches-py/data_batch_3` | 31035999 | `0F00D98EBFB30B3EC0AD19F9756DC2630B89003E10525F5E148445E82AA6A1F9` | delete after remote verification |
| `phase6/data/cifar-10-batches-py/data_batch_4` | 31035696 | `3F7BB240661948B8F4D53E36EC720D8306F5668BD0071DCB4E6C947F78E9682B` | delete after remote verification |
| `phase6/data/cifar-10-batches-py/data_batch_5` | 31035623 | `D91802434D8376BBAEEADF58A737E3A1B12AC839077E931237E0DCD43ADCB154` | delete after remote verification |
| `phase6/data/cifar-10-batches-py/readme.html` | 88 | `4D1C3FB199D6A183AE03F5162B469D7BC04EDF2FAD9547BD5F224271D52F98E5` | delete after remote verification |
| `phase6/data/cifar-10-batches-py/test_batch` | 31035526 | `F53D8D457504F7CFF4EA9E021AFCF0E0AD8E24A91F3FC42091B8ADEF61157831` | delete after remote verification |
| `phase6/data/cifar-10-python.tar.gz` | 170498071 | `6D958BE074577803D12ECDEFD02955F39262C83C16FE9348329D7FE0B5C001CE` | delete after remote verification |
| `phase6/first12.stderr.log` | 0 | `E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855` | delete after remote verification |
| `phase6/first12.stdout.log` | 0 | `E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855` | delete after remote verification |
| `phase6/records/fit/v3_7501_ClosedLoop-SC-proto_0.001.json` | 6145883 | `AFD75A6AAEE7C32EF9867522BD3C85BCAF4C2AA8428FD056DF669C0CD122E24F` | delete after remote verification |
| `phase6/records/fit/v3_7501_ClosedLoop-SC-proto_0.003.json` | 6161738 | `D70D870BD3CE6259346E67E420F45FFFCAF8798D40F02012B3BB1C8835595635` | delete after remote verification |
| `phase6/records/fit/v3_7501_Cold-AdamW_0.001.json` | 6111900 | `CE8E46FE68B4931E6744266F4FD53E4CB84BE4645C0933315661B47FAECFA8E5` | delete after remote verification |
| `phase6/records/fit/v3_7501_Cold-AdamW_0.002.json` | 6103086 | `3F8D8FF8F25E2B1478FF596B0AEBA71FC7421A7B2A45512F13B28140EF1B351C` | delete after remote verification |
| `phase6/records/fit/v3_7501_Cold-AdamW_0.003.json` | 6121153 | `6CCFB8AE4DA872BCCBAB74A6D12E9CD7A3D750432276C997AE68DFB8D27F152E` | delete after remote verification |
| `phase6/records/fit/v3_7501_Cold-AdamW_0.005.json` | 6143401 | `A91FA9825B832CC65B647BDBB0E16A2868F8B73D5D10ED48343F7B65DC57CCFE` | delete after remote verification |
| `phase6/records/fit/v3_7501_RAdam_0.001.json` | 6210368 | `4ADF4DF65A0EECD7AC5A1BE9768D46F1861A6E9D9833BC23BEFF203572F8F5ED` | delete after remote verification |
| `phase6/records/fit/v3_7501_RAdam_0.002.json` | 6208434 | `284EF053C801F5FE5D4446307B281A5CD29F786A589E869574F6B3396E64432D` | delete after remote verification |
| `phase6/records/fit/v3_7501_RAdam_0.003.json` | 6205090 | `DF39B19DD3DBCA2A7AB8A78C053191BDD1D42457C67E7D621C4BF5BF6BC13F85` | delete after remote verification |
| `phase6/records/fit/v3_7501_RAdam_0.005.json` | 6228637 | `BC0F4ADF7BB054BF1E579A5D8D1FB8D44CD47E8DFE1ABEA7148264F0F96182B4` | delete after remote verification |
| `phase6/records/fit/v3_7501_Warm225-AdamW_0.001.json` | 6116470 | `5A76F4731455DF20A7EC2F98215C5713EDFE36675A93947B162E053BB9B6A838` | delete after remote verification |
| `phase6/records/fit/v3_7501_Warm225-AdamW_0.002.json` | 6111568 | `ABBB4EC0DFDF8CB8A2FC61711EEF1977D2BD06B985531379617C34F94F46969B` | delete after remote verification |
| `phase6/records/fit/v3_7501_Warm225-AdamW_0.003.json` | 6113637 | `510965B56C52E05D950D359782939ECD0B91602230B3BB8FEC6691AF3A9CD899` | delete after remote verification |
| `phase6/records/fit/v3_7501_Warm225-AdamW_0.005.json` | 6136346 | `DE60566D047A603FD22C007E052F48B7461497821A6992BD81C97A0B33A81885` | delete after remote verification |
| `phase6/records/fit/v3_7502_ClosedLoop-SC-proto_0.001.json` | 6143903 | `BF0418ABCDDA56CAE6FCC27846EA2E9BFD1377F97614088BF14074B752DB7EF6` | delete after remote verification |
| `phase6/records/fit/v3_7502_ClosedLoop-SC-proto_0.003.json` | 6161326 | `E8CC928EA82778AF69A281E4ECF1A57812168C9708C56990915D1174CF85D21F` | delete after remote verification |
| `phase6/records/fit/v3_7502_Cold-AdamW_0.001.json` | 6114102 | `F11B2F158098CC7D62ABA12FC7CA4702F4EA67A9C4B2B62BEF736F2B1DD65819` | delete after remote verification |
| `phase6/records/fit/v3_7502_Cold-AdamW_0.002.json` | 6104498 | `91DDD4F3A24D96AB94901063C5F1822923EC93AB20162F284E7D013A37A74064` | delete after remote verification |
| `phase6/records/fit/v3_7502_Cold-AdamW_0.003.json` | 6120737 | `D6BAFF9DC1BE18965BDA82C589DD67E0E94CB8CB241200C79649818D04C2C519` | delete after remote verification |
| `phase6/records/fit/v3_7502_Cold-AdamW_0.005.json` | 6142594 | `0504B8867C1F5FFE477583A7049CE3FEEBD67A72DC49E1BB5BC98B496EE10DBE` | delete after remote verification |
| `phase6/records/fit/v3_7502_RAdam_0.001.json` | 6210135 | `6B82771AA7C58B38ECCEF8621DDAD245E51CAB4CCD089CA9A24E2B6278E28344` | delete after remote verification |
| `phase6/records/fit/v3_7502_RAdam_0.002.json` | 6208320 | `C04C47140637196EC07A96F87A2EAD11D7DD3864D970FF5DF428134A2026B341` | delete after remote verification |
| `phase6/records/fit/v3_7502_RAdam_0.003.json` | 6202129 | `1E4498ED48C12D69F25CA4082AEB8D584B9B790BCD4B211CE731791239C94725` | delete after remote verification |
| `phase6/records/fit/v3_7502_RAdam_0.005.json` | 6227717 | `67237C52BFCEAC60D37053F786F88E2DF62935DDF1CD8E638EBD8EBA5D26EA6C` | delete after remote verification |
| `phase6/records/fit/v3_7502_Warm225-AdamW_0.001.json` | 6119455 | `1FA8F90900696692FABB02E359E20BD636C5F9F70CAFD4E8E72CA9C634157269` | delete after remote verification |
| `phase6/records/fit/v3_7502_Warm225-AdamW_0.002.json` | 6109692 | `78A7569A42A7AE92CD4B12A3544F0C7FF1EFD4E284F4A1F63C9FDB801769145C` | delete after remote verification |
| `phase6/records/fit/v3_7502_Warm225-AdamW_0.003.json` | 6135091 | `44C941883E261BDA5E83FF39D5D997D3888D35D98C3C010D6E98D50BB1F20C33` | delete after remote verification |
| `phase6/records/fit/v3_7502_Warm225-AdamW_0.005.json` | 6139656 | `AF04D159A3F4F4BAE76734DE0616FFC2AD64820F9086B5B351BA55265353CA28` | delete after remote verification |
| `phase6/records/fit/v3_7503_Cold-AdamW_0.001.json` | 6110065 | `25463D9B48B87D1BF0642F1FB96B2AEDB39912283340A78D270D48C970559A6D` | delete after remote verification |
| `phase6/records/fit/v3_7503_Cold-AdamW_0.002.json` | 6110891 | `57B8B3E5D67212F31A56AC585A4A2C298E5F5254B3481B23C94B42E3CA2CF66B` | delete after remote verification |
| `phase6/records/fit/v3_7503_Cold-AdamW_0.003.json` | 6139493 | `81C625903F3C74D3211654F8536D401FB676A55C2DEC08F0FEDA4007FF0EFC66` | delete after remote verification |
| `phase6/records/fit/v3_7503_RAdam_0.001.json` | 6209630 | `207687499C870F6D9B1C76DA7D5A46806F60560B44592CE669385C6BD952E163` | delete after remote verification |
| `phase6/records/fit/v3_7503_RAdam_0.002.json` | 6207322 | `C1CEA58ED6C12FEE5C60572317D6069F3BA27D5E1EDC6673C7FDEB22D0FEF304` | delete after remote verification |
| `phase6/records/fit/v3_7503_Warm225-AdamW_0.001.json` | 6115494 | `FC88C70025FE0732C39FD2AAC6DC1315F4F8C7D77FB483EC1948E46087616096` | delete after remote verification |
| `phase6/records/fit/v3_7503_Warm225-AdamW_0.002.json` | 6111230 | `471996D67302FB88020304DAFEAB8877CF38731080DC9336238A2070F815FFE1` | delete after remote verification |
| `phase6/records/fit/v3_7503_Warm225-AdamW_0.003.json` | 6130809 | `3A43D58CB0B1875A171AEC12F95A2A8BBC78EAAB648CE1CF694D2E63CD511D5B` | delete after remote verification |
| `phase6/results/stop2_progress/progress.json` | 173 | `E5D2D75C8C1FB308B8135B33AB3F9BDAA5E8BD814CFEA5A046594830DE7E138A` | delete after remote verification |
| `phase6/states32/tmpl_q9famo` | 62914560 | `1C48C108D4437CF39150D0F5406AB04B5D329AC9E2ED5A2EE51C6CD9110C34F1` | delete after remote verification |
| `phase6/states32/v3_7501_Cold-AdamW_0.001.pt` | 64720404 | `C0EA94EE687FEF86B6BEB17089081DB93890DD26BBB68C56FDA77288A5C27751` | delete after remote verification |
| `phase6/states32/v3_7501_Cold-AdamW_0.003.pt` | 64720404 | `2B48A127613D3DA5B83DE4AE2EE910C68EE51F3B2A7E00E7C7F20C77970A271E` | delete after remote verification |
| `phase6/states32/v3_7501_Warm225-AdamW_0.001.pt` | 64720437 | `51C36CAE984ED4C23B13F36807B520C0608532375740050CD2E519E838449386` | delete after remote verification |
| `phase6/states32/v3_7501_Warm225-AdamW_0.003.pt` | 64720437 | `5769DF723391CAB2CC9290A4DC2C49C28EE94C828BCF191AEAC54DB848E98C8C` | delete after remote verification |
| `phase6/states32/v3_7502_Cold-AdamW_0.001.pt` | 64720404 | `91667A1DAF86D3A7D74E31BA32D0E98C2EF7C4FC0C52A42756EEE72693666A05` | delete after remote verification |
| `phase6/states32/v3_7502_Cold-AdamW_0.003.pt` | 64720404 | `6B8B05D5841C1AF27A7C9344966A53443CA27A29B075404453E6A4C9FF5989ED` | delete after remote verification |
| `phase6/states32/v3_7502_Warm225-AdamW_0.001.pt` | 64720437 | `E9FAB950243099BCD115FA094400BDE95510ADCE2580019FCA5C99EDB4ACFF25` | delete after remote verification |
| `phase6/states32/v3_7502_Warm225-AdamW_0.003.pt` | 64720437 | `38BE43B1CD9E5E14B9AB1AFC39265AA330C6BC20DF9DE5C17590C671A033C246` | delete after remote verification |
| `phase6/stop2_report.py` | 8793 | `EBC585ACFAB0EDD0BFA267010364E74F052BAFA54EFE308AE95AB97EDBD1B3AF` | delete after remote verification |
| `phase6/stop2_runner.py` | 2629 | `04BFABA30C957639CF54246DCB6834C5409E97F2A43A3C0BEF6871FDD0F6071E` | delete after remote verification |
| `phase6/stop2_state_replace.py` | 2935 | `3D5FA394336E764C136277ACC558EEA7B8949DCF657890D6E2D94BAFF6819949` | delete after remote verification |
