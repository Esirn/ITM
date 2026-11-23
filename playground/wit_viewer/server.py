#!/usr/bin/env python3
"""Local read-only directory browser with live WIT decoding, no uploads."""
import argparse,json,os,sys
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit,unquote
from core import ROOT,VIEW_ROOT,list_recordings,load_record,render_player
LEGACY=ROOT/'playground/wit_20261106_analysis'

class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*args,**kwargs):super().__init__(*args,directory=str(LEGACY),**kwargs)
    def reply(self,value,status=200,content_type='application/json; charset=utf-8'):
        body=json.dumps(value,ensure_ascii=False,allow_nan=False).encode() if isinstance(value,(dict,list)) else value.encode()
        self.send_response(status);self.send_header('Content-Type',content_type);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
    def do_GET(self):
        path=unquote(urlsplit(self.path).path)
        try:
            if path=='/health':return self.reply(dict(status='ok',service='wit-directory-viewer-v1',pid=os.getpid()))
            if path in ('/','/index.html','/player.html'):
                return self.reply((VIEW_ROOT/'index.html').read_text(),content_type='text/html; charset=utf-8')
            if path=='/173826710/player.html':
                self.send_response(302);self.send_header('Location','/?record=20261106T173826710');self.end_headers();return
            if path=='/api/recordings':
                records=list_recordings();default=next((r['id'] for r in records if r['ready']),None)
                return self.reply(dict(recordings=records,default_id=default,source='playground/data_wit'))
            if path.startswith('/api/recordings/'):
                rest=path[len('/api/recordings/'):].split('/');record=load_record(rest[0])
                if len(rest)==1:return self.reply({k:record[k] for k in ['summary','analysis','notes']})
                if len(rest)==2 and rest[1]=='data':return self.reply(record['data'])
                if len(rest)==2 and rest[1]=='player':return self.reply(render_player(record),content_type='text/html; charset=utf-8')
                return self.reply(dict(error='没有此资源'),404)
            if path.startswith('/legacy/'):
                self.path=self.path[len('/legacy'):];return super().do_GET()
            return super().do_GET()
        except FileNotFoundError as exc:self.reply(dict(error='没有找到文件或录制：'+str(exc)),404)
        except (ValueError,IndexError,UnicodeError) as exc:self.reply(dict(error='记录读取失败：'+str(exc)),422)
        except (BrokenPipeError,ConnectionResetError):pass

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--bind',default='0.0.0.0');parser.add_argument('--port',type=int,default=8003);args=parser.parse_args()
    server=ThreadingHTTPServer((args.bind,args.port),Handler)
    print(f'WIT directory viewer: http://{args.bind}:{args.port}/; raw recordings read-only',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
