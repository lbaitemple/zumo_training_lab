import {defineConfig} from 'vite';
export default defineConfig({base:'./',build:{outDir:'../docs/lab',emptyOutDir:true,target:'es2022',assetsInlineLimit:0},worker:{format:'es'}});
