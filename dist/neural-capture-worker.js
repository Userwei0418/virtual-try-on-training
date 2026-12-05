const WIDTH = 384;
const HEIGHT = 576;
const canvas = new OffscreenCanvas(WIDTH, HEIGHT);
const context = canvas.getContext("2d");

self.onmessage = ({data: {id, bitmap, packet, pixelsOffset}}) => {
  try {
    context.drawImage(bitmap, 0, 0, WIDTH, HEIGHT);
    const rgba = context.getImageData(0, 0, WIDTH, HEIGHT).data;
    if (packet.byteLength !== pixelsOffset + rgba.byteLength) {
      throw new Error("Invalid neural frame layout");
    }
    new Uint8Array(packet, pixelsOffset).set(rgba);
    self.postMessage({id, packet}, [packet]);
  } catch (error) {
    self.postMessage({id, error: error.message});
  } finally {
    bitmap.close();
  }
};
