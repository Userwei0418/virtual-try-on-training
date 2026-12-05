const WIDTH = 384;
const HEIGHT = 576;
const FRAME_OFFSET = 12 + 33 * 4;
const canvas = new OffscreenCanvas(WIDTH, HEIGHT);
const context = canvas.getContext("2d");

self.onmessage = ({data: {id, bitmap, packet}}) => {
  try {
    context.drawImage(bitmap, 0, 0, WIDTH, HEIGHT);
    const rgba = context.getImageData(0, 0, WIDTH, HEIGHT).data;
    new Uint8Array(packet, FRAME_OFFSET).set(rgba);
    self.postMessage({id, packet}, [packet]);
  } catch (error) {
    self.postMessage({id, error: error.message});
  } finally {
    bitmap.close();
  }
};
