【ローカルにインストールしたTeXLiveを利用する場合】
次のコマンドでコンパイル可能です．
ptex2pdf -l -u sotsuken3_rombun

【Overleafを利用する場合】
和文を利用するため次の準備が必要です．
1. latexmkrc（を含むすべてのファイル）をOverleaf上にコピーする．
2. 元からあるmain.texを削除する．
3. OverleafのFile -> Settings -> Compiler にてCompilerをLaTeXに設定する．
