"""Lossless-color PNG I/O for Diamond Sparkle Studio.

Pixel values are intentionally treated as display-referred PNG RGB (not linear
EXR/Octane radiance). No render/view transforms are applied. Blender does NOT
ship with Pillow on every installation, so an stdlib PNG decoder/encoder is
provided as a fallback for normal non-interlaced PNGs.
"""
import os
import struct
import zlib
import numpy as np

try:
    from PIL import Image as PILImage
    HAS_PIL = True
except ImportError:
    PILImage = None
    HAS_PIL = False

_SIGNATURE = b'\x89PNG\r\n\x1a\n'


def _chunk(tag, data):
    return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)


def _read_png_stdlib(path):
    """Decode standard RGB, RGBA, gray, gray+alpha and indexed PNGs.

    Supports 8- and 16-bit lossless colors, with no interlacing. In case of
    unusual interlaced PNGs, install Pillow for Blender's Python runtime.
    """
    with open(path, 'rb') as fh:
        if fh.read(8) != _SIGNATURE:
            raise ValueError('Not a PNG file: ' + os.path.basename(path))
        pieces=[]
        ihdr=None
        palette=None
        transparency=None
        while True:
            size_bytes=fh.read(4)
            if len(size_bytes)!=4:
                raise ValueError('PNG ended before IEND')
            n=struct.unpack('>I',size_bytes)[0]
            if n > 1 << 28:
                raise ValueError('Unreasonably large PNG chunk')
            tag=fh.read(4)
            payload=fh.read(n)
            crc_bytes=fh.read(4)
            if len(tag)!=4 or len(payload)!=n or len(crc_bytes)!=4:
                raise ValueError('Truncated PNG chunk')
            if (zlib.crc32(tag+payload) & 0xffffffff) != struct.unpack('>I',crc_bytes)[0]:
                raise ValueError('PNG CRC mismatch in ' + tag.decode('ascii','replace'))
            if tag==b'IHDR': ihdr=payload
            elif tag==b'PLTE': palette=payload
            elif tag==b'tRNS': transparency=payload
            elif tag==b'IDAT': pieces.append(payload)
            elif tag==b'IEND': break
        if ihdr is None:
            raise ValueError('PNG missing IHDR')
        w,h,depth,kind,compression,filter_mode,interlace=struct.unpack('>IIBBBBB',ihdr)
        if w<1 or h<1 or w*h > 250_000_000:
            raise ValueError('Invalid PNG dimensions')
        if interlace!=0:
            raise ValueError('Interlaced PNG not supported without Pillow. Use non-interlaced PNG from Octane.')
        if compression != 0 or filter_mode !=0:
            raise ValueError('Unsupported PNG compression/filter method')
        if depth not in (8,16) or kind not in (0,2,3,4,6):
            raise ValueError('Unsupported PNG pixel format. Use RGB/RGBA PNG at 8 or 16 bits.')
        if kind==3 and depth!=8:
            raise ValueError('Indexed PNG must be 8-bit without Pillow')
        channels={0:1,2:3,3:1,4:2,6:4}[kind]
        bpp=channels * (depth // 8)
        stride=w*bpp
        data=zlib.decompress(b''.join(pieces))
        expected=(stride+1)*h
        if len(data)!=expected:
            raise ValueError(f'Corrupt PNG scanline data: expected {expected}, got {len(data)}')
        raw=np.frombuffer(data,dtype=np.uint8)
        result=np.empty((h,stride),dtype=np.uint8)
        last=np.zeros(stride,dtype=np.uint8)
        offset=0
        for row_index in range(h):
            flt=int(raw[offset]);offset+=1
            line=np.array(raw[offset:offset+stride],dtype=np.uint8)
            offset+=stride
            if flt==0:
                pass
            elif flt==1:  # Sub: cumulative sum separately by component byte
                for k in range(bpp):
                    line[k::bpp] = np.cumsum(line[k::bpp], dtype=np.uint32) % 256
            elif flt==2:  # Up
                line=(line.astype(np.uint16)+last.astype(np.uint16)).astype(np.uint8)
            elif flt==3:  # Average
                for i in range(stride):
                    a=int(line[i-bpp]) if i>=bpp else 0
                    b=int(last[i])
                    line[i]=(int(line[i])+(a+b)//2)&255
            elif flt==4:  # Paeth
                for i in range(stride):
                    a=int(line[i-bpp]) if i>=bpp else 0
                    b=int(last[i])
                    c=int(last[i-bpp]) if i>=bpp else 0
                    p=a+b-c
                    pa=abs(p-a);pb=abs(p-b);pc=abs(p-c)
                    pr=a if pa<=pb and pa<=pc else (b if pb<=pc else c)
                    line[i]=(int(line[i])+pr)&255
            else:
                raise ValueError('Invalid PNG filter: ' + str(flt))
            result[row_index]=line
            last=line

    if depth==16:
        samples=result.reshape((h,w,channels*2)).copy().view('>u2').reshape((h,w,channels))
        normalized=samples.astype(np.float32)/65535.
    else:
        normalized=result.reshape((h,w,channels)).astype(np.float32)/255.

    if kind==6:
        rgba=normalized
    elif kind==2:
        rgba=np.concatenate((normalized,np.ones((h,w,1),dtype=np.float32)),axis=2)
    elif kind==4:
        rgba=np.concatenate((np.repeat(normalized[...,:1],3,axis=2),normalized[...,1:2]),axis=2)
    elif kind==0:
        rgba=np.concatenate((np.repeat(normalized,3,axis=2),np.ones((h,w,1),dtype=np.float32)),axis=2)
    elif kind==3:
        if palette is None:
            raise ValueError('Indexed PNG missing palette')
        pal=np.frombuffer(palette,dtype=np.uint8).reshape((-1,3))
        idx=result.reshape((h,w)).astype(np.int32)
        if idx.max()>=len(pal):
            raise ValueError('PNG palette index out of range')
        rgb=pal[idx].astype(np.float32)/255.
        a=np.ones((h,w,1),dtype=np.float32)
        if transparency is not None:
            tr=np.frombuffer(transparency,dtype=np.uint8)
            a[...,0]=np.where(idx<len(tr),tr[np.minimum(idx,len(tr)-1)]/255.,1.)
        rgba=np.concatenate((rgb,a),axis=2)
    return np.ascontiguousarray(rgba,dtype=np.float32)


def _write_png_stdlib(path,rgba):
    h,w=rgba.shape[:2]
    u8=np.rint(np.clip(rgba,0.,1.)*255.).astype(np.uint8)
    # Color channels are stored verbatim; no view transform or gamma changes.
    payload=b''.join(b'\x00'+u8[y].tobytes() for y in range(h))
    ihdr=struct.pack('>IIBBBBB',w,h,8,6,0,0,0)
    with open(path,'wb') as fh:
        fh.write(_SIGNATURE)
        fh.write(_chunk(b'IHDR',ihdr))
        fh.write(_chunk(b'sRGB',b'\x00'))
        fh.write(_chunk(b'IDAT',zlib.compress(payload,level=4)))
        fh.write(_chunk(b'IEND',b''))


def load_png(path):
    if HAS_PIL:
        with PILImage.open(path) as im:
            return np.asarray(im.convert('RGBA'),dtype=np.float32).copy()/255.
    return _read_png_stdlib(path)


def save_png(path,rgba):
    rgba=np.asarray(rgba,dtype=np.float32)
    if rgba.ndim!=3 or rgba.shape[2]!=4:
        raise ValueError('Output image must have RGBA channels')
    os.makedirs(os.path.dirname(os.path.realpath(path)),exist_ok=True)
    if HAS_PIL:
        PILImage.fromarray(np.rint(np.clip(rgba,0.,1.)*255.).astype(np.uint8),'RGBA').save(
            path,format='PNG',compress_level=4)
    else:
        _write_png_stdlib(path,rgba)


def load_mask(path,size,channel):
    rgba=load_png(path)
    if rgba.shape[:2]!=size:
        raise ValueError('Mask dimensions do not match PNG: '+os.path.basename(path))
    if channel=='ALPHA':
        return rgba[...,3].copy()
    mask=rgba[...,:3].max(axis=2)
    if channel=='RGB_ALPHA': mask*=rgba[...,3]
    return mask.copy()
