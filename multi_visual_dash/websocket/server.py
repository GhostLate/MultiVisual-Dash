import asyncio
import logging
import multiprocessing
from asyncio import Queue
from typing import Union

import websockets

logging.basicConfig(level=logging.INFO)


class WebSocketServer(multiprocessing.Process):
    clients = set()

    def __init__(self, address: str, port: Union[int, str]):
        multiprocessing.Process.__init__(self)
        self.address = address
        self.port = port
        self.msg_queue = Queue()
        self.dash_client_path = "/dash_client"
        self.start()

    async def send_from_queue(self):
        while not self.msg_queue.empty():
            dash_clients = [client for client in self.clients if client.request.path == self.dash_client_path]
            if len(dash_clients) > 0:
                message = self.msg_queue.get_nowait()
                for dash_client in dash_clients:
                    await dash_client.msg_queue.put(message)
            else:
                break

    def run(self):
        try:
            asyncio.run(self.main())
        except KeyboardInterrupt:
            logging.info(f'server: closed by keyboard interrupt')

    async def main(self):
        async with websockets.serve(self.ws_handler, self.address, self.port,
                                    max_size=None, max_queue=None) as self.websocket:
            await asyncio.Future()

    async def unregister(self, ws: websockets.ServerConnection):
        self.clients.remove(ws)
        logging.info(f'server: {ws.remote_address[0]}:{ws.remote_address[1]}{ws.request.path} disconnected')

    async def register(self, ws: websockets.ServerConnection):
        if ws.request.path == self.dash_client_path and not hasattr(ws, 'msg_queue'):
            ws.msg_queue = Queue()
        self.clients.add(ws)
        await self.send_from_queue()
        logging.info(f'server: {ws.remote_address[0]}:{ws.remote_address[1]}{ws.request.path} connected')

    async def ws_handler(self, ws: websockets.ServerConnection):
        await self.register(ws)
        try:
            if ws.request.path == self.dash_client_path:
                await self.dash_distribute(ws)
            else:
                await self.distribute(ws)
        except websockets.ConnectionClosedError:
            logging.info(f'server: {ws.remote_address[0]}:{ws.remote_address[1]}{ws.request.path} closed as it was lost')
        finally:
            await self.unregister(ws)
            logging.info(f'server: {ws.remote_address[0]}:{ws.remote_address[1]}{ws.request.path} unregistered')

    async def dash_distribute(self, ws: websockets.ServerConnection):
        async for _ in ws:
            message = await ws.msg_queue.get()
            await ws.send(message)
            logging.info(f'server: message was sent to {ws.remote_address[0]}:{ws.remote_address[1]}{ws.request.path}')
            await asyncio.sleep(0)

    async def distribute(self, ws: websockets.ServerConnection):
        async for message in ws:
            dash_client_exist = False
            for client in self.clients:
                if client.request.path == self.dash_client_path:
                    dash_client_exist = True
                    await client.msg_queue.put(message)
                    logging.info(f'server: message was put client msg_queue')

            if not dash_client_exist:
                await self.msg_queue.put(message)
                logging.info(f'server: message was put server msg_queue')
            await asyncio.sleep(0)
            
    def stop(self):
        self.websocket.close()
