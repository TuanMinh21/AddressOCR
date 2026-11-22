import os
import zipfile
import glob
from pathlib import Path

def create_pptx_from_images(image_paths, output_pptx_path):
    """
    Constructs an ECMA-376 OpenXML PowerPoint (.pptx) file containing the slides
    in 16:9 widescreen format (12192000 x 6858000 EMUs / 13.333 x 7.5 inches),
    embedding each high-resolution slide image.
    """
    num_slides = len(image_paths)
    out_path = Path(output_pptx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        # 1. [Content_Types].xml
        content_types = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
            '  <Default Extension="png" ContentType="image/png"/>',
            '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
            '  <Default Extension="xml" ContentType="application/xml"/>',
            '  <Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>',
            '  <Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>',
            '  <Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>'
        ]
        for i in range(1, num_slides + 1):
            content_types.append(
                f'  <Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
            )
        content_types.append('</Types>')
        z.writestr("[Content_Types].xml", "\n".join(content_types))

        # 2. _rels/.rels
        root_rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
            '  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>\n'
            '</Relationships>'
        )
        z.writestr("_rels/.rels", root_rels)

        # 3. ppt/presentation.xml
        pres_lines = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
            '<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">',
            '  <p:sldMasterIdLst>',
            '    <p:sldMasterId id="2147483648" r:id="rId1"/>',
            '  </p:sldMasterIdLst>',
            '  <p:sldIdLst>'
        ]
        for i in range(1, num_slides + 1):
            pres_lines.append(f'    <p:sldId id="{255 + i}" r:id="rId{i + 1}"/>')
        pres_lines.extend([
            '  </p:sldIdLst>',
            '  <p:sldSz cx="12192000" cy="6858000" type="screen16x9"/>',
            '  <p:notesSz cx="6858000" cy="9144000"/>',
            '</p:presentation>'
        ])
        z.writestr("ppt/presentation.xml", "\n".join(pres_lines))

        # 4. ppt/_rels/presentation.xml.rels
        pres_rels = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
            '  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>'
        ]
        for i in range(1, num_slides + 1):
            pres_rels.append(
                f'  <Relationship Id="rId{i + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>'
            )
        pres_rels.append('</Relationships>')
        z.writestr("ppt/_rels/presentation.xml.rels", "\n".join(pres_rels))

        # 5. Slide Master
        slide_master = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">\n'
            '  <p:cSld>\n'
            '    <p:spTree>\n'
            '      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>\n'
            '      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>\n'
            '    </p:spTree>\n'
            '  </p:cSld>\n'
            '  <p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>\n'
            '  <p:sldLayoutIdLst>\n'
            '    <p:sldLayoutId id="2147483649" r:id="rId1"/>\n'
            '  </p:sldLayoutIdLst>\n'
            '</p:sldMaster>'
        )
        z.writestr("ppt/slideMasters/slideMaster1.xml", slide_master)

        slide_master_rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
            '  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>\n'
            '</Relationships>'
        )
        z.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", slide_master_rels)

        # 6. Slide Layout (Blank Layout)
        slide_layout = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank">\n'
            '  <p:cSld name="Blank">\n'
            '    <p:spTree>\n'
            '      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>\n'
            '      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>\n'
            '    </p:spTree>\n'
            '  </p:cSld>\n'
            '  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>\n'
            '</p:sldLayout>'
        )
        z.writestr("ppt/slideLayouts/slideLayout1.xml", slide_layout)

        slide_layout_rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
            '  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>\n'
            '</Relationships>'
        )
        z.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", slide_layout_rels)

        # 7. Slides and Media
        for i, img_path in enumerate(image_paths, 1):
            with open(img_path, "rb") as f:
                img_data = f.read()
            z.writestr(f"ppt/media/image{i}.png", img_data)

            # Slide XML embedding full-bleed picture (12192000 x 6858000 EMUs)
            slide_xml = (
                f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
                f'<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">\n'
                f'  <p:cSld>\n'
                f'    <p:spTree>\n'
                f'      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>\n'
                f'      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>\n'
                f'      <p:pic>\n'
                f'        <p:nvPicPr>\n'
                f'          <p:cNvPr id="{10 + i}" name="SlideImage{i}"/>\n'
                f'          <p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr>\n'
                f'          <p:nvPr/>\n'
                f'        </p:nvPicPr>\n'
                f'        <p:blipFill>\n'
                f'          <a:blip r:embed="rId2"/>\n'
                f'          <a:stretch><a:fillRect/></a:stretch>\n'
                f'        </p:blipFill>\n'
                f'        <p:spPr>\n'
                f'          <a:xfrm>\n'
                f'            <a:off x="0" y="0"/>\n'
                f'            <a:ext cx="12192000" cy="6858000"/>\n'
                f'          </a:xfrm>\n'
                f'          <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>\n'
                f'        </p:spPr>\n'
                f'      </p:pic>\n'
                f'    </p:spTree>\n'
                f'  </p:cSld>\n'
                f'  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>\n'
                f'</p:sld>'
            )
            z.writestr(f"ppt/slides/slide{i}.xml", slide_xml)

            # Slide relationships (layout + embedded media image)
            slide_rels = (
                f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
                f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
                f'  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>\n'
                f'  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/image{i}.png"/>\n'
                f'</Relationships>'
            )
            z.writestr(f"ppt/slides/_rels/slide{i}.xml.rels", slide_rels)

    print(f"--> Successfully created presentation: {out_path.resolve()}")
    print(f"    Total slides: {num_slides}")
    print(f"    File size: {out_path.stat().st_size / 1024:.1f} KB")

if __name__ == "__main__":
    png_dir = Path("presentation/slides_png")
    imgs = sorted(png_dir.glob("slide_*.png"))
    if not imgs:
        print("No slide images found in presentation/slides_png/")
        exit(1)

    output_pptx = Path("presentation/Vietnamese_Storefront_Address_OCR_Presentation.pptx")
    create_pptx_from_images(imgs, output_pptx)

